import torch
import torch.distributed as dist


def encode_tiles(vae, x=None):
    rank, size = dist.get_rank(), dist.get_world_size()
    assert size == 4 and vae.tile_size == 256 and vae.tile_overlap_min == 64
    if rank == 0:
        assert x.shape == (1, 3, 17, 480, 832) and x.dtype == torch.float32
        x = x.contiguous()
    else:
        x = torch.empty((1, 3, 17, 480, 832), device=torch.cuda.current_device(), dtype=torch.float32)
    dist.broadcast(x, src=0)
    ys, yl, yo = vae.split_tiles(x.shape[-2])
    xs, xl, xo = vae.split_tiles(x.shape[-1])
    tiles = [x[..., y:y+h, s:s+w] for y, h in zip(ys, yl) for s, w in zip(xs, xl)]
    assert len(tiles) % size == 0
    count = len(tiles) // size
    local = torch.cat([vae.encode(t) for t in tiles[rank*count:(rank+1)*count]], dim=0).contiguous()
    gathered = local.new_empty((count*size, *local.shape[1:]))
    dist.all_gather_into_tensor(gathered, local)
    if rank:
        return None
    encoded = gathered.split(1)
    rows = [encoded[i:i+len(xs)] for i in range(0, len(encoded), len(xs))]
    ly, lx = [v//vae.vae_ratio for v in yo], [v//vae.vae_ratio for v in xo]
    result = []
    for i, row in enumerate(rows):
        pieces = []
        for j, tile in enumerate(row):
            if i:
                tile = vae.blend(rows[i-1][j], tile, ly[i-1], dim=-2)
            if j:
                tile = vae.blend(row[j-1], tile, lx[j-1], dim=-1)
            if i < len(rows)-1:
                tile = tile[..., :-ly[i], :]
            if j < len(row)-1:
                tile = tile[..., :, :-lx[j]]
            pieces.append(tile)
        result.append(torch.cat(pieces, dim=-1))
    return torch.cat(result, dim=-2)


def install(vae):
    original = vae.tiled_encode
    vae.tiled_encode = lambda x: encode_tiles(vae, x)

    def restore():
        vae.tiled_encode = original

    return restore
