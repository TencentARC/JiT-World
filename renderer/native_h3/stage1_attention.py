"""Per-block conditions, official W6 time visibility, independent labels, and memory references."""
import math
import torch
from torch.nn.attention.flex_attention import BlockMask
from attention import allows

REFERENCE = 5


def memory_allows(qrole, qblock, krole, kblock):
    # A reference reads only itself; only noisy targets of later blocks read it.
    # Its group (object or -1 background) still passes through the regional rule.
    reference = (krole == REFERENCE) & (((qrole == 3) & (kblock < qblock)) |
                                        ((qrole == REFERENCE) & (qblock == kblock)))
    return allows(qrole, qblock, krole, kblock) | reference


def stage1_mask(runs, groups, regions, device, *, dense_reference=True):
    """Intersect temporal and regional permissions without a token-square mask.

    runs: (start, stop, role, absolute block, sample); role 4 is label padding,
    role 5 a memory reference whose block is its source block (-1: first frame).
    groups: -1 ordinary, -2 padding, >=0 independent object label.
    regions: membership of clean/noisy video tokens in each object's box.
    """
    groups, regions = groups.cpu().long(), regions.cpu().bool()
    # An unannotated frame has no object labels; keep one empty internal mask column.
    if regions.ndim == 2 and regions.shape[1] == 0:
        regions = torch.zeros((regions.shape[0], 1), dtype=torch.bool)
    total, tile = runs[-1][1], 128
    if groups.shape != (total,) or regions.shape[0] != total or regions.shape[1] < 1:
        raise ValueError('Stage1 region metadata differs from packed rows')
    count = math.ceil(total / tile)
    capacity = 1 << (count - 1).bit_length()
    run_ids = torch.empty(total, dtype=torch.long)
    for index, (start, stop, *_rest) in enumerate(runs):
        run_ids[start:stop] = index
    run_roles = torch.tensor([run[2] for run in runs])
    run_chunks = torch.tensor([run[3] for run in runs])
    run_samples = torch.tensor([run[4] for run in runs])
    roles, chunks, samples = (value[run_ids] for value in (run_roles, run_chunks, run_samples))
    objects, sample_count = regions.shape[1], int(samples.max()) + 1

    def allowed(_batch, _head, q, k):
        sq, sk = q.clamp(max=total - 1), k.clamp(max=total - 1)
        a, b = group_gpu[sq], group_gpu[sk]
        regional = (((a < 0) & (b < 0)) | ((a >= 0) & (a == b)) |
                    ((a >= 0) & region_gpu[sk, a.clamp(min=0)]) |
                    ((b >= 0) & region_gpu[sq, b.clamp(min=0)]))
        valid = ((a != -2) & (b != -2) & (sample_gpu[sq] == sample_gpu[sk]) &
                 memory_allows(role_gpu[sq], chunk_gpu[sq], role_gpu[sk], chunk_gpu[sk]) & regional)
        # A private self edge avoids empty softmax rows; real tokens never read padding.
        return ((q < total) & (k < total) & (valid | ((a == -2) & (q == k))))

    group_gpu, region_gpu = groups.to(device), regions.to(device)
    role_gpu, chunk_gpu, sample_gpu = (value.to(device) for value in (roles, chunks, samples))
    if torch.device(device).type == 'cpu' and dense_reference:
        if total > 4096:
            raise ValueError('Dense CPU attention is limited to small checks')
        return allowed(0, 0, torch.arange(total)[:, None], torch.arange(total)[None, :])

    # Bucket captured lookup shapes like the pinned temporal mask implementation.
    object_capacity = 1 << (objects - 1).bit_length()
    region_gpu = torch.nn.functional.pad(region_gpu, (0, object_capacity - objects,
                                                     0, capacity * tile - total))
    group_gpu, role_gpu, chunk_gpu, sample_gpu = (
        torch.nn.functional.pad(value, (0, capacity * tile - total), value=-10)
        for value in (group_gpu, role_gpu, chunk_gpu, sample_gpu))
    for value in (region_gpu, group_gpu, role_gpu, chunk_gpu, sample_gpu):
        torch._dynamo.mark_static(value)

    # Count each run inside each compute tile. No [tokens,tokens] allocation.
    tile_ids = torch.arange(total) // tile
    counts = torch.bincount(tile_ids * len(runs) + run_ids,
                            minlength=count * len(runs)).reshape(count, -1).float()
    visible_runs = ((run_samples[:, None] == run_samples[None, :]) &
                    memory_allows(run_roles[:, None], run_chunks[:, None],
                           run_roles[None, :], run_chunks[None, :])).float()
    time_pairs = counts @ visible_runs @ counts.T
    kind_ids = torch.where(groups < 0, samples, groups + sample_count)
    kinds = torch.bincount(tile_ids * (objects + sample_count) + kind_ids,
                          weights=(groups != -2).float(),
                          minlength=count * (objects + sample_count)).reshape(count, -1).float()
    inside = torch.nn.functional.pad(regions.float(), (0, 0, 0, count * tile - total))
    inside = inside.reshape(count, tile, objects).sum(1)
    region_pairs = (kinds @ kinds.T + kinds[:, sample_count:] @ inside.T +
                    inside @ kinds[:, sample_count:].T)
    sizes = counts.sum(1)
    pairs_per_tile = sizes[:, None] * sizes[None, :]
    full = (time_pairs == pairs_per_tile) & (region_pairs == pairs_per_tile)
    # This intersection may retain extra partial tiles; mask_mod resolves them exactly.
    partial = (time_pairs > 0) & (region_pairs > 0) & ~full
    padding_tiles = torch.bincount(tile_ids, weights=(groups == -2).float(), minlength=count) > 0
    partial |= torch.diag(padding_tiles)

    def metadata(values):
        table = torch.zeros(capacity, capacity, dtype=torch.int32)
        table[:count, :count] = values
        return (table.sum(-1).int()[None, None].to(device),
                table.argsort(dim=-1, descending=True, stable=True).int()[None, None].to(device))

    pn, pi = metadata(partial)
    fn, fi = metadata(full)
    mask = BlockMask.from_kv_blocks(pn, pi, fn, fi, BLOCK_SIZE=tile,
                                   mask_mod=allowed, seq_lengths=(total, total))
    for name in ('kv_num_blocks', 'kv_indices', 'full_kv_num_blocks', 'full_kv_indices',
                 'q_num_blocks', 'q_indices', 'full_q_num_blocks', 'full_q_indices'):
        torch._dynamo.mark_static(getattr(mask, name))
    return mask
