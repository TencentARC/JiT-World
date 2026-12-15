import numpy as np


def build_plan(runs, groups, regions, temporal):
    groups = np.asarray(groups)
    regions = np.asarray(regions, dtype=bool)
    total = len(groups)
    role, block, sample = np.empty((3, total), dtype=np.int64)
    for start, stop, r, b, s in runs:
        role[start:stop], block[start:stop], sample[start:stop] = r, b, s
    buckets = {}
    for q in np.flatnonzero(groups != -2):
        key = (role[q], block[q], sample[q], groups[q], regions[q].tobytes())
        buckets.setdefault(key, []).append(q)
    segments = []
    for query in buckets.values():
        q = query[0]
        a = groups[q]
        regional = ((a < 0) & (groups < 0)) | ((a >= 0) & (groups == a))
        if a >= 0:
            regional |= regions[:, a]
        regional |= (groups >= 0) & regions[q, np.maximum(groups, 0)]
        visible = temporal(role[q], block[q], role, block)
        keys = np.flatnonzero(visible & regional & (groups != -2) & (sample == sample[q]))
        assert len(keys), (q, role[q], block[q], a)
        segments.append((np.asarray(query), keys))
    return segments, np.flatnonzero(groups == -2)


def on_device(plan, device, start=0, stop=None):
    import torch

    segments, padding = plan
    selected = []
    for query, keys in segments:
        keep = query >= start
        if stop is not None:
            keep &= query < stop
        if keep.any():
            selected.append((torch.as_tensor(query[keep] - start, device=device),
                             torch.as_tensor(keys, device=device)))
    keep = padding >= start
    if stop is not None:
        keep &= padding < stop
    return selected, torch.as_tensor(padding[keep] - start, device=device)


def attention(q, k, v, plan, start=0):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    segments, padding = plan
    result = torch.empty_like(q)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for query, keys in segments:
            values = [tensor.index_select(1, ids).transpose(1, 2)
                      for tensor, ids in ((q, query), (k, keys), (v, keys))]
            out = scaled_dot_product_attention(*values).transpose(1, 2)
            result.index_copy_(1, query, out)
    if len(padding):
        result.index_copy_(1, padding, v.index_select(1, padding + start))
    return result
