"""Binary joint attention, sparse tile metadata; no positive attention bias."""
import math
import torch
from torch.nn.attention.flex_attention import BlockMask


def regional_mask(groups, regions, device, sample_ids=None):
    """groups=-1: original global/visual/box/audio tokens; >=0: local label.

    regions[N, objects] is true only for target-video positions. Object labels
    interact with themselves and their video region, never other text or audio.
    Build tile counts from O(N*objects) metadata, without an N*N token matrix.
    """
    groups = groups.cpu().long()
    regions = regions.cpu().bool()
    total, objects, tile = len(groups), regions.shape[1], 128
    sample_ids = torch.zeros(total,dtype=torch.long) if sample_ids is None else sample_ids.cpu().long()
    samples = int(sample_ids.max())+1
    if sample_ids.shape != groups.shape or int(sample_ids.min())<0:raise ValueError('Invalid sample boundaries')
    if regions.shape[0] != total or objects < 1:
        raise ValueError('Invalid regional attention metadata')
    count = math.ceil(total/tile)
    padded = count*tile
    kind_ids = torch.where(groups<0,sample_ids,groups+samples)
    kinds = torch.nn.functional.one_hot(kind_ids,objects+samples).float()
    kinds = torch.nn.functional.pad(kinds,(0,0,0,padded-total)).reshape(count,tile,-1).sum(1)
    inside = torch.nn.functional.pad(regions.float(),(0,0,0,padded-total)).reshape(count,tile,-1).sum(1)
    # Pair classes are disjoint: original-original, same label, label-video.
    pairs = kinds@kinds.T + kinds[:,samples:]@inside.T + inside@kinds[:,samples:].T
    size = kinds.sum(1)
    full = pairs == size[:,None]*size[None,:]
    partial = (pairs > 0) & ~full
    def metadata(values):
        return (values.sum(-1).int()[None,None].to(device),
                values.int().argsort(dim=-1,descending=True,stable=True).int()[None,None].to(device))
    pn,pi=metadata(partial);fn,fi=metadata(full)
    group_gpu,region_gpu=groups.to(device),regions.to(device)
    sample_gpu=sample_ids.to(device)
    def allowed(batch,head,q,k):
        sq,sk=q.clamp(max=total-1),k.clamp(max=total-1)
        a,b=group_gpu[sq],group_gpu[sk]
        return ((q<total)&(k<total)&(sample_gpu[sq]==sample_gpu[sk])&(
            ((a<0)&(b<0)) | ((a>=0)&(a==b)) |
            ((a>=0)&region_gpu[sk,a.clamp(min=0)]) |
            ((b>=0)&region_gpu[sq,b.clamp(min=0)])))
    if torch.device(device).type=='cpu':
        if total>4096:raise ValueError('CPU dense reference is limited to small validation samples')
        return allowed(0,0,torch.arange(total)[:,None],torch.arange(total)[None,:])
    return BlockMask.from_kv_blocks(pn,pi,fn,fi,BLOCK_SIZE=tile,
                                   mask_mod=allowed,seq_lengths=(total,total))
