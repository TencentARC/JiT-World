"""SolarWM packed SP and compiled FlexAttention, with per-block box conditions."""
import bootstrap  # noqa: F401  (adds the bundled sources to sys.path)
import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import flex_attention
from diffsynth.models.minimax_h3_dit import MiniMaxH3DiTBlock, _apply_rope, _modulate_scale_shift, _modulate_gate
from solarwm.backends.minimax_h3.distributed import sequence_all_to_all


def _flex(q, k, v, mask):
    # Same fail-closed compile boundary as SolarWM/model.py: never allocate
    # the full H3 attention matrix through Flex's eager fallback.
    if not torch.compiler.is_dynamo_compiling():
        raise RuntimeError('FlexAttention must run inside its compiled graph')
    return flex_attention(q, k, v, block_mask=mask)


compiled_flex = torch.compile(_flex,backend='inductor',fullgraph=True,dynamic=True,mode='default')


def chunked_mlp(module,hidden,chunk_tokens=4096):
    """Token-independent MLP in bounded chunks, to cap peak activation memory."""
    if len(hidden)<=chunk_tokens:return module(hidden)
    return torch.cat([module(part) for part in hidden.split(chunk_tokens)],dim=0)


def allows(qrole, qblock, krole, kblock):
    own = qblock == kblock
    return ((own & (qrole <= 1) & (krole <= qrole)) |
            ((qrole == 2) & ((own & (krole <= 1)) | ((krole == 2) & (kblock <= qblock)))) |
            ((qrole == 3) & ((own & (krole <= 1)) |
             ((krole == 2) & (kblock < qblock) & (kblock >= qblock-5)) |
             (own & (krole == 3)))))


class ParallelBlock(MiniMaxH3DiTBlock):
    """Native block math; SP exchanges sequence rows for attention heads."""
    def forward(self, x, *, t_emb, combined_indices, rope_freqs, mask, sequence_lengths=None):
        shift, scale, gate, ms, mc, mg = self.adaln_proj(t_emb)
        h = _modulate_scale_shift(self.norm1(x), shift, scale, combined_indices)
        attn = self.attn
        qkv = attn.qkv_proj(h).view(-1, attn.num_heads, 3, attn.head_dim)
        q = _apply_rope(attn.q_norm(qkv[:, :, 0]), rope_freqs)[None]
        k = _apply_rope(attn.k_norm(qkv[:, :, 1]), rope_freqs)[None]
        v = qkv[:, :, 2][None]
        q, k, v = [sequence_all_to_all(value, 2, 1) for value in (q, k, v)]
        if mask is None:
            # A packed batch shares projections/FSDP gathers, while attention
            # remains independent per sample and accepts variable prompt lengths.
            lengths = sequence_lengths or (q.shape[1],)
            outputs = []
            offset = 0
            for sample_index, length in enumerate(lengths):
                end = offset+length
                qs, ks, vs = (value[:,offset:end].transpose(1,2) for value in (q,k,v))
                value = F.scaled_dot_product_attention(qs, ks, vs)
                outputs.append(value.transpose(1,2))
                offset = end
            out = torch.cat(outputs,dim=1)
        else:
            qs,ks,vs=(value.transpose(1,2).contiguous() for value in (q,k,v))
            out = (compiled_flex(qs,ks,vs,mask) if q.is_cuda
                   else F.scaled_dot_product_attention(qs,ks,vs,attn_mask=mask)).transpose(1,2)
        out = sequence_all_to_all(out, 1, 2)[0].flatten(1)
        x = _modulate_gate(x, gate, attn.out_proj(out), combined_indices)
        # Python locals would otherwise keep the multi-GB attention buffers
        # alive through the MLP allocation.
        del qkv,q,k,v,out
        h = _modulate_scale_shift(self.norm2(x), ms, mc, combined_indices)
        return _modulate_gate(x, mg, chunked_mlp(self.mlp,h), combined_indices)
