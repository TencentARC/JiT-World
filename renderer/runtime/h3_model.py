"""Independent Q/K/V adapters while preserving native H3's packed head order."""
import torch
from torch import nn


TARGETS = ['attn.qkv_proj.q_proj', 'attn.qkv_proj.k_proj', 'attn.qkv_proj.v_proj',
           'attn.out_proj', 'mlp.fc1', 'mlp.fc2']


class SplitQKV(nn.Module):
    def __init__(self, linear, num_heads, head_dim):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, head_dim
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        if linear.out_features != num_heads * 3 * head_dim:
            raise ValueError('QKV dimensions do not match the H3 head layout')
        weight = linear.weight.reshape(num_heads, 3, head_dim, linear.in_features)
        bias = None if linear.bias is None else linear.bias.reshape(num_heads, 3, head_dim)
        for i, name in enumerate(('q_proj', 'k_proj', 'v_proj')):
            projection = nn.Linear(linear.in_features, num_heads * head_dim,
                                   bias=bias is not None, device='meta', dtype=linear.weight.dtype)
            projection.weight = nn.Parameter(weight[:, i].reshape(-1, linear.in_features).contiguous(),
                                             requires_grad=linear.weight.requires_grad)
            if bias is not None:
                projection.bias = nn.Parameter(bias[:, i].reshape(-1).contiguous(),
                                               requires_grad=linear.bias.requires_grad)
            setattr(self, name, projection)

    def forward(self, x):
        shape = (*x.shape[:-1], self.num_heads, self.head_dim)
        values = [projection(x).reshape(shape) for projection in (self.q_proj, self.k_proj, self.v_proj)]
        return torch.stack(values, dim=-2).flatten(-3)


def split_qkv(dit):
    for block in (*dit.blocks, *dit.token_refiner.blocks):
        attn = block.attn
        if not isinstance(attn.qkv_proj, SplitQKV):
            attn.qkv_proj = SplitQKV(attn.qkv_proj, attn.num_heads, attn.head_dim)
    return dit


