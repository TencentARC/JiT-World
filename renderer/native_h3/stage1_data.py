"""Bound the number of object-label tokens fed to the box-conditioned model."""


def truncate_labels(condition, token_limit=512, object_limit=512):
    """Keep the global prompt and a prefix of object-label tokens and matching regions."""
    lengths = condition['text_lengths']
    if sum(lengths[1:]) <= token_limit and len(lengths)-1 <= object_limit:
        return condition
    kept, remaining = [], token_limit
    for length in lengths[1:1+object_limit]:
        if remaining <= 0:
            break
        kept.append(min(length, remaining))
        remaining -= kept[-1]
    stop = lengths[0]+sum(kept)
    offset, ranges = lengths[0], []
    for length in kept:
        ranges.append([offset, offset+length]);offset += length
    return dict(condition, prompt=condition['prompt'][:stop],
        text_token_tags=condition['text_token_tags'][:stop],
        text_groups=condition['text_groups'][:stop], text_lengths=[lengths[0], *kept],
        object_token_ranges=ranges, object_spatial_mask=condition['object_spatial_mask'][:, :len(kept)])
