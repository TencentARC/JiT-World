from types import MethodType

import torch


def install(generator, cache, *, compact=False):
    from diffsynth.models.minimax_h3_dit import patchify_video, unpatchify_video, _modulate_scale_shift
    from solarwm.backends.minimax_h3.distributed import contiguous_packed_bounds, sequence_all_gather, state

    dit = generator.dit
    original = generator.forward
    original_pack = generator._pack_sample
    embeddings = {}

    def save_projection(module, args):
        if cache.get('enabled') and 'prepared' not in cache:
            cache['video_rows'] = args[0].clone()

    dit.video_patch_proj.register_forward_pre_hook(save_projection)

    def pack(*args, **kwargs):
        packed = original_pack(*args, **kwargs)
        if cache.get('enabled') and 'prepared' not in cache:
            cache['prepared'] = (packed[0].clone(), *packed[1:])
            start, stop, _ = cache['target']
            refs = sum(b-a for a,b,role,_ in packed[4] if role == 5)
            offset = len(cache['video_rows']) - refs - (stop-start)
            cache['video_target'] = slice(offset, offset+stop-start)
            embeddings.setdefault(cache['time_key'], packed[6])
        return packed

    generator._pack_sample = pack

    def capture(module, args, kwargs):
        if cache.get('enabled') and 'layer_kwargs' not in cache:
            cache['layer_kwargs'] = kwargs

    dit.blocks[0].register_forward_pre_hook(capture, with_kwargs=True)

    for projection in [layer.adaln_proj for layer in dit.blocks] + [dit.final_layer.adaln_proj]:
        original_projection = projection.forward
        tables = {}

        def modulation(module, value, *, original_projection=original_projection, tables=tables):
            if not cache.get('enabled'):
                return original_projection(value)
            key = cache['time_key']
            if key not in tables:
                tables[key] = original_projection(value)
            return tables[key]

        projection.forward = MethodType(modulation, projection)

    def forward(module, conditions, noisy, t, r=None, **kwargs):
        if not cache.get('enabled'):
            return original(conditions, noisy, t, r, **kwargs)
        assert not torch.is_grad_enabled() and noisy.shape[0] == 1
        assert kwargs.get('feature_layer') is None and not kwargs.get('features_only')
        values = torch.stack((torch.as_tensor(t, device=noisy.device).reshape(()),
                              torch.as_tensor(r, device=noisy.device).reshape(()))).float()
        key = (*values.tolist(), float(conditions[0]['audio_t']))
        cache['time_key'] = key
        if 'prepared' not in cache:
            return original(conditions, noisy, t, r, **kwargs)

        hidden, inverse, tags, rope, runs, outputs, _, groups = cache['prepared']
        start, stop, total = cache['target']
        rows = cache['video_rows']
        take = cache['video_target']
        rows[take] = patchify_video(noisy[:, :, -5:]).float()
        projected = dit.video_patch_proj(rows).to(torch.bfloat16)[take]
        if key not in embeddings:
            prefix = torch.tensor([1., .999, key[2]], device=noisy.device)
            times = torch.cat((prefix, values[:1]))
            end_times = torch.cat((prefix, values[1:]))
            embeddings[key] = (.75*dit.time_embedder(times, dtype=torch.float32)
                               + .25*dit.delta_embedding(end_times, dtype=torch.float32))
        temb = embeddings[key]
        sp = state()
        layer_kwargs = dict(cache['layer_kwargs'], t_emb=temb)
        if compact:
            bounds = [contiguous_packed_bounds(stop-start, sp_size=sp.sp_size, sp_rank=i)
                      for i in range(sp.sp_size)]
            left, right = bounds[sp.sp_rank]
            sp.sequence_lengths = tuple(b-a for a,b in bounds)
            cache['compact_active'] = True
            cache['compact_lengths'] = sp.sequence_lengths
            local_inverse = inverse[start+left:start+right]
            hidden = projected[left:right]
            layer_kwargs.update(combined_indices=(inverse*3+tags)[start+left:start+right],
                                rope_freqs=rope[start+left:start+right])
        else:
            left, right = contiguous_packed_bounds(total, sp_size=sp.sp_size, sp_rank=sp.sp_rank)
            hidden = hidden.clone()
            hidden[start:stop] = projected
            hidden = hidden[left:right]
            local_inverse = inverse[left:right]
        for layer in dit.blocks:
            hidden = layer(hidden, **layer_kwargs)
        final = dit.final_layer
        shift, scale = final.adaln_proj(temb)
        h = _modulate_scale_shift(final.norm(hidden), shift, scale, local_inverse)
        logits = sequence_all_gather(final.video_out(h.float())[None], dim=1)[0]
        if not compact:
            logits = logits[outputs]
        return unpatchify_video(logits, 5, *noisy.shape[-2:]).float()

    generator.forward = MethodType(forward, generator)
