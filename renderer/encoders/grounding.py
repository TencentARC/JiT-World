"""Independent entity text and binary masks for H3 regional attention."""
import numpy as np
import torch
from PIL import Image, ImageDraw

SCHEMA = 'jit-world-regional-v1'


def frame_groups(count):
    groups, start, i = [], 0, 0
    while start < count:
        stop = min(count, start + (1, 4, 4, 4, 4)[i % 5])
        groups.append(list(range(start, stop)))
        start, i = stop, i + 1
    return groups


def box_conditions(annotation, object_ids, width=832, height=480, color_seed=None, stable_colors=False):
    """Text-free outlines and binary patch masks from the SAME frame boxes.

    Overlap preserves both objects; no guessed depth ordering. Missing
    tracks contribute zero, and identity/color stays fixed throughout the clip.
    """
    import colorsys
    if width % 32 or height % 32:
        raise ValueError('Target dimensions must be divisible by 32')
    lookup = {track: i for i, track in enumerate(object_ids)}
    colors = [tuple(round(c*255) for c in colorsys.hsv_to_rgb(i/len(lookup), .72, 1.))
              for i in range(len(lookup))]
    if stable_colors:
        from hashlib import sha256
        hues = [int.from_bytes(sha256(track.encode()).digest()[:4], 'big') / 2**32 for track in object_ids]
        colors = [tuple(round(c*255) for c in colorsys.hsv_to_rgb(hue, .72, 1.)) for hue in hues]
    elif color_seed is not None:
        import random
        rng = random.Random(color_seed)
        offset = rng.random()
        colors = [tuple(round(c*255) for c in colorsys.hsv_to_rgb((offset+i/len(lookup))%1., .72, 1.))
                  for i in range(len(lookup))]
        rng.shuffle(colors)
    gh, gw = height//32, width//32
    x0, y0 = np.arange(gw)/gw, np.arange(gh)/gh
    masks = np.zeros((len(annotation['frames']), gh, gw, len(lookup)), np.bool_)
    frames = []
    for t, frame in enumerate(annotation['frames']):
        image = Image.new('RGB', (width, height), 'black')
        draw = ImageDraw.Draw(image)
        seen = set()
        for obj in frame['objects']:
            track = obj['track_id']
            if track not in lookup or track in seen:
                raise ValueError(f'Unknown or duplicate track in frame {t}: {track}')
            seen.add(track)
            a, b, c, d = obj['xyxy']
            if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
                raise ValueError('xyxy must be normalized and clipped to the visible frame')
            j = lookup[track]
            dx = np.maximum(0, np.minimum(x0+1/gw, c)-np.maximum(x0, a))*gw
            dy = np.maximum(0, np.minimum(y0+1/gh, d)-np.maximum(y0, b))*gh
            masks[t, :, :, j] = (dy[:, None]*dx[None, :]) > 0
            draw.rectangle((round(a*(width-1)), round(b*(height-1)),
                            round(c*(width-1)), round(d*(height-1))),
                           outline=colors[j], width=max(2, round(height/120)))
        frames.append(image)
    weights = np.stack([masks[g].any(axis=0) for g in frame_groups(len(frames))])
    return frames, torch.from_numpy(weights.reshape(len(weights)*gh*gw, len(lookup)))
