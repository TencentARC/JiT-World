from types import MethodType

import torch
from torch.nn.attention.flex_attention import BlockMask


def install(model, *, prepared=False, compact=False, segmented=False):
    from attention import chunked_mlp, compiled_flex
    from diffsynth.models.minimax_h3_dit import _apply_rope, _modulate_gate, _modulate_scale_shift
    from solarwm.backends.minimax_h3.distributed import contiguous_packed_bounds, sequence_all_to_all, state
    from stage1_attention import memory_allows

    generator = model.generator
    original_pack = generator._pack_sample
    cache = {}
    if segmented:
        import sys
        from .segmented_attention import attention, build_plan, on_device

        native = sys.modules[type(generator).__module__]
        original_mask = native.stage1_mask

        def stage_mask(runs, groups, regions, device):
            mask = original_mask(runs, groups, regions, device)
            mask.segment_plan = build_plan(runs, groups.cpu().numpy(), regions.cpu().numpy(), memory_allows)
            return mask

        native.stage1_mask = stage_mask

    def pack(*args, **kwargs):
        packed = original_pack(*args, **kwargs)
        if 'target' not in cache:
            runs = packed[4]
            [(start, stop, role, block)] = [row for row in runs if row[2] == 3]
            assert not any(memory_allows(qrole, qblock, role, block)
                           for a, _, qrole, qblock in runs if a != start and qrole != 4)
            cache['target'] = start, stop, len(packed[0])
        return packed

    def exchange_target(value, scatter, gather):
        sp = state()
        old = sp.sequence_lengths
        sp.sequence_lengths = cache['lengths']
        try:
            return sequence_all_to_all(value, scatter, gather)
        finally:
            sp.sequence_lengths = old

    def query_mask(mask, start, stop):
        tile, _ = mask.BLOCK_SIZE
        first, last = start // tile, (stop + tile - 1) // tile
        origin = first * tile

        def allowed(batch, head, q, k):
            return mask.mask_mod(batch, head, q + origin, k)

        tables = [value[..., first:last].contiguous() if value.ndim == 3
                  else value[..., first:last, :].contiguous()
                  for value in (mask.kv_num_blocks, mask.kv_indices,
                                mask.full_kv_num_blocks, mask.full_kv_indices)]
        sliced = BlockMask.from_kv_blocks(*tables, BLOCK_SIZE=mask.BLOCK_SIZE, mask_mod=allowed,
                                          seq_lengths=(stop-origin, mask.seq_lengths[1]), compute_q_blocks=False)
        return sliced, start-origin

    def forward(layer, x, *, t_emb, combined_indices, rope_freqs, mask, sequence_lengths=None, index):
        start, stop, total = cache['target']
        sp = state()
        if 'lengths' not in cache:
            bounds = [contiguous_packed_bounds(total, sp_size=sp.sp_size, sp_rank=rank)
                      for rank in range(sp.sp_size)]
            cache['lengths'] = tuple(max(0, min(b, stop)-max(a, start)) for a,b in bounds)
            a,b = bounds[sp.sp_rank]
            cache['local'] = slice(min(b-a, max(0, start-a)), max(0, min(b, stop)-a))
        take = slice(None) if cache.get('compact_active') else cache['local']
        shift, scale, gate, ms, mc, mg = layer.adaln_proj(t_emb)
        attn = layer.attn
        fixed = cache.get(index)
        if fixed is None:
            h = _modulate_scale_shift(layer.norm1(x), shift, scale, combined_indices)
            qkv = attn.qkv_proj(h).view(-1, attn.num_heads, 3, attn.head_dim)
            q = _apply_rope(attn.q_norm(qkv[:,:,0]), rope_freqs)[None]
            k = _apply_rope(attn.k_norm(qkv[:,:,1]), rope_freqs)[None]
            v = qkv[:,:,2][None]
            q,k,v = sequence_all_to_all(torch.cat((q,k,v)),2,1).split(1,dim=0)
            cache[index] = (k,v)
            if segmented:
                if 'full_plan' not in cache:
                    cache['full_plan'] = on_device(mask.segment_plan, q.device)
                out = attention(q,k,v,cache['full_plan'])
            else:
                values = [value.transpose(1,2).contiguous() for value in (q,k,v)]
                out = compiled_flex(*values,mask).transpose(1,2)
            out = sequence_all_to_all(out,1,2)[0].flatten(1)
            x = _modulate_gate(x, gate, attn.out_proj(out), combined_indices)
            h = _modulate_scale_shift(layer.norm2(x), ms, mc, combined_indices)
            return _modulate_gate(x, mg, chunked_mlp(layer.mlp,h), combined_indices)


        idx, rope = combined_indices[take], rope_freqs[take]
        target = x[take]
        n = len(x)
        def original_shape(value):
            if cache.get('compact_active'):
                return value
            padded = value.new_zeros((n,value.shape[-1]))
            padded[take] = value
            return padded

        if len(target):
            h = _modulate_scale_shift(layer.norm1(target), shift, scale, idx)
            qkv = attn.qkv_proj(original_shape(h))[take].view(-1, attn.num_heads, 3, attn.head_dim)
            q = _apply_rope(attn.q_norm(qkv[:,:,0]), rope)
            k = _apply_rope(attn.k_norm(qkv[:,:,1]), rope)
            v = qkv[:,:,2]
            packed = torch.stack((q,k,v))
        else:
            packed = x.new_empty((3,0,attn.num_heads,attn.head_dim))
        exchange = sequence_all_to_all if cache.get('compact_active') else exchange_target
        q, k_new, v_new = exchange(packed,2,1).split(1,dim=0)
        k,v = fixed
        k[:,start:stop] = k_new
        v[:,start:stop] = v_new
        if segmented:
            if 'target_plan' not in cache:
                cache['target_plan'] = on_device(mask.segment_plan,q.device,start,stop)
            out = attention(q,k,v,cache['target_plan'],start)
        else:
            if 'mask' not in cache:
                cache['mask'] = query_mask(mask,start,stop)
            sliced,pad = cache['mask']
            q = torch.nn.functional.pad(q.transpose(1,2).contiguous(),(0,0,pad,0))
            out = compiled_flex(q,k.transpose(1,2).contiguous(),v.transpose(1,2).contiguous(),
                                sliced)[:,:,pad:].transpose(1,2)
        out = exchange(out,1,2)[0].flatten(1)
        if len(target):
            target = _modulate_gate(target,gate,attn.out_proj(original_shape(out))[take],idx)
            h = _modulate_scale_shift(layer.norm2(target),ms,mc,idx)
            x[take] = _modulate_gate(target,mg,chunked_mlp(layer.mlp,original_shape(h))[take],idx)
        return x

    generator._pack_sample = pack
    for index, layer in enumerate(generator.dit.blocks):
        def bound(layer, x, *, index=index, **kwargs):
            if not cache.get('enabled'):
                return type(layer).forward(layer,x,**kwargs)
            return forward(layer,x,index=index,**kwargs)
        layer.forward = MethodType(bound,layer)

    if prepared:
        from .prepared_denoise import install as install_prepared
        install_prepared(generator, cache, compact=compact)
    else:
        assert not compact

    def reset(enabled=True):
        cache.clear()
        if enabled:
            cache['enabled'] = True

    return reset
