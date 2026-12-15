from math import ceil

import torch
from diffsynth.models.minimax_h3_video_vae import _VIDEO_LATENTS_MEAN, _VIDEO_LATENTS_STD


class IncrementalDecode:
    def __init__(self, vae):
        self.vae = vae
        assert (vae.tokens_chunk_size, vae.token_overlap, vae.vae_ratio_t, vae.frame_pre_padding, vae.frame_overlap) == (5,2,4,3,5)
        self.mean = torch.tensor(_VIDEO_LATENTS_MEAN,device='cuda').view(1,24,1,1,1)
        self.std = torch.tensor(_VIDEO_LATENTS_STD,device='cuda').view(1,24,1,1,1)

    def window(self, current, next_tokens, past_overlap):
        assert current.shape[2]==5 and next_tokens.shape[2]==2
        z = torch.cat((current,next_tokens),dim=2).to(device='cuda',dtype=torch.float32)
        decoded = self.vae.tiled_decode(z*self.std+self.mean)
        part = decoded[:,:,3:20]
        if past_overlap is not None:
            part = self.vae.blend(past_overlap,part,self.vae.frame_overlap,dim=2)
        return self.vae.processor.revert_tensor(part.float()), decoded[:,:,23:28].contiguous()


def batch_tiles(vae, z, batch, parallel=False):
    H,W=z.shape[-2]*vae.vae_ratio,z.shape[-1]*vae.vae_ratio
    ys,yl,yo=vae.split_tiles(H)
    xs,xl,xo=vae.split_tiles(W)
    a=vae.vae_ratio
    tiles=[z[...,y//a:(y+h)//a,x//a:(x+w)//a] for y,h in zip(ys,yl) for x,w in zip(xs,xl)]
    if parallel:
        import torch.distributed as dist
        world, rank = dist.get_world_size(), dist.get_rank()
        per_rank = ceil(len(tiles)/world)
        padded = tiles + [tiles[-1]]*(per_rank*world-len(tiles))
        assigned = padded[rank*per_rank:(rank+1)*per_rank]
        local = (vae.decode(torch.cat(assigned,dim=0)) if batch > 1
                 else torch.cat([vae.decode(tile) for tile in assigned],dim=0)).contiguous()
        gathered = local.new_empty((per_rank*world,*local.shape[1:]))
        dist.all_gather_into_tensor(gathered,local)
        decoded = gathered[:len(tiles)].split(1)
    else:
        decoded=[]
        for i in range(0,len(tiles),batch):
            decoded.extend(vae.decode(torch.cat(tiles[i:i+batch],dim=0)).split(1))
    nx=len(xs)
    rows=[decoded[i:i+nx] for i in range(0,len(decoded),nx)]
    result=[]
    for i,row in enumerate(rows):
        out=[]
        for j,tile in enumerate(row):
            if i: tile=vae.blend(rows[i-1][j],tile,yo[i-1],dim=-2)
            if j: tile=vae.blend(row[j-1],tile,xo[j-1],dim=-1)
            if i<len(ys)-1: tile=tile[...,:-yo[i],:]
            if j<len(xs)-1: tile=tile[...,:,:-xo[j]]
            out.append(tile)
        result.append(torch.cat(out,dim=-1))
    return torch.cat(result,dim=-2)


def install_mixed_tiles(vae, batch=20, tile=256, parallel=False):
    vae.tile_size=tile
    vae.tile_overlap_min=64 if tile==256 else 32
    stock=vae.tiled_decode
    embed=vae.decoder.x_embedder.register_forward_pre_hook(lambda m,args:(args[0].to(m.weight.dtype),))
    norm=vae.decoder.norm_out.register_forward_pre_hook(lambda m,args:(args[0].to(m.weight.dtype),))
    vae.tiled_decode=lambda z:batch_tiles(vae,z,batch,parallel)

    def uninstall():
        embed.remove()
        norm.remove()
        vae.tiled_decode=stock
        vae.tile_size,vae.tile_overlap_min=256,64

    return uninstall

