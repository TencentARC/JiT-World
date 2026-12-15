"""Assemble per-block native conditions using the existing box/Qwen encoder."""
import torch


def align_live_tracks(previous, current):
    history_ids, current_ids = previous['track_ids'], current['track_ids']
    if history_ids == current_ids:
        return previous, current
    all_ids = list(dict.fromkeys([*history_ids, *current_ids]))
    if len(all_ids) > 512:
        raise ValueError('Adjacent blocks exceed the model capacity of 512 object tracks')
    union = {track: index for index, track in enumerate(all_ids)}

    def remap(condition):
        groups = condition['text_groups'].clone()
        regions = condition['object_spatial_mask']
        columns = torch.tensor([union[track] for track in condition['track_ids']], dtype=torch.long)
        aligned = regions.new_zeros((len(regions), len(all_ids)))
        aligned[:, columns] = regions
        positive = groups >= 0
        groups[positive] = columns[groups[positive]]
        return dict(condition, text_groups=groups, object_spatial_mask=aligned)

    return remap(previous), remap(current)


def encode_condition_block(annotation_frames, track_ids, base, encode_block, labels, frame_ids, block_index,
                           *, stable_colors=False):
    from grounding import box_conditions
    if len(annotation_frames) != 17 or len(frame_ids) != 17 or len(labels) != len(track_ids):
        raise ValueError('Need exactly 17 frames and one label per ordered track')
    box_frames, regions = box_conditions(dict(frames=annotation_frames), track_ids,
                                        color_seed=42, stable_colors=stable_colors)
    c = encode_block(box_frames, base['audio'], float(base.get('audio_t', 1.)))
    parts = [c['prompt'], *[value for value, _ in labels]]
    c['prompt'] = torch.cat(parts)
    c['text_token_tags'] = torch.cat([c['text_token_tags'], *[tags for _, tags in labels]])
    c['text_lengths'] = [len(part) for part in parts]
    c['text_groups'] = torch.repeat_interleave(torch.arange(-1, len(labels)), torch.tensor(c['text_lengths']))
    offset, ranges = len(parts[0]), []
    for part in parts[1:]:
        ranges.append([offset, offset+len(part)])
        offset += len(part)
    c.update(object_token_ranges=ranges, object_spatial_mask=regions,
             box_mask_source='shared_annotation', color_seed=42, track_ids=list(track_ids),
             source_frame_ids=frame_ids, block_index=block_index,
             box_t=5, box_h=30, box_w=52, height=30, width=52)
    return c


