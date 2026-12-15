"""Pack one complete generated block as a history reference for the next block."""

import torch


def full_block_reference(video, source_block, memory_slot):
    if video.shape != (24, 5, 30, 52) or not torch.isfinite(video).all():
        raise ValueError('Need one finite complete H3 block [24,5,30,52]')
    if memory_slot not in (0, 1) or source_block < 0:
        raise ValueError('Need a past source block and one of two memory slots')
    rows = video.detach().reshape(24, 5, 15, 2, 26, 2).permute(1, 2, 4, 0, 3, 5).reshape(1950, 96)
    return dict(rows=rows, latent_t=5, latent_h=30, latent_w=52, group=-1,
                block=-3+memory_slot, source_block=source_block,
                reference_kind='static_scene_block', scene_reference_kind='static_scene_block')
