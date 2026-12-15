"""Static-scene H3: first frame, previous block, full historical references.

Camera pose selects history outside DiT. No RepEncoder or instance crop path.
"""
import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn

STAGE1_SOURCE = Path(__file__).resolve().parents[1]/'native_h3'


def _one_per_sample(conditions, batch):
    if isinstance(conditions, dict):
        values = [conditions]
    else:
        values = [sample[0] if isinstance(sample, (list, tuple)) and len(sample) == 1 else sample
                  for sample in conditions]
    if len(values) != batch or any(not isinstance(value, dict) for value in values):
        raise ValueError('Supply one current block condition per sample')
    return values


def _recent_per_sample(conditions, batch, count):
    if batch == 1 and (not conditions or isinstance(conditions[0], dict)):
        values = [conditions]
    else:
        values = conditions
    if len(values) != batch or any(len(value) != count for value in values):
        raise ValueError('Every real recent clean chunk needs its existing condition')
    return values


def _patchify_image(image):
    channels, height, width = image.shape
    return image.reshape(channels, height//2, 2, width//2, 2).permute(1, 3, 0, 2, 4).reshape(-1, 96)


def _scene_references(first_frame, sample, height, width):
    if first_frame is None:
        return []
    return [dict(rows=_patchify_image(first_frame[sample, :, 0]), latent_h=height,
                 latent_w=width, group=-1, block=-1, scene_reference_kind='first_frame')]


class H3SceneModel(nn.Module):
    def __init__(self, generator, *, image_size=(480, 832)):
        super().__init__()
        if generator.stage != 'stage_1':
            raise ValueError('Scene conditioning requires the actual causal Stage1 BoxModel')
        self.generator, self.image_size = generator, tuple(image_size)

    def forward(self, noisy, t, conditions, clean_history, recent_conditions, first_frame,
                memory4, camera5=None, camera5_K=None, *, r=None, block_index=None,
                position_origin=None, scene_history=None):
        # Camera arguments are accepted for caller compatibility, never injected into DiT.
        del camera5, camera5_K
        if noisy.ndim != 5 or noisy.shape[1:3] != (24, 5) or tuple(noisy.shape[-2:]) != (30, 52):
            raise ValueError('Current noisy H3 block must be [B,24,5,30,52]')
        batch, _, _, height, width = noisy.shape
        if (clean_history.ndim != 5 or clean_history.shape[:2] != (batch, 24)
                or clean_history.shape[-2:] != (height, width) or clean_history.shape[2] % 5
                or clean_history.shape[2] > 5):
            raise ValueError('Supply only the immediately preceding complete H3 block, or empty history')
        count = clean_history.shape[2]//5
        current = _one_per_sample(conditions, batch)
        previous = _recent_per_sample(recent_conditions, batch, count)
        if first_frame is not None:
            if first_frame.ndim == 4:
                first_frame = first_frame[:, :, None]
            if first_frame.shape != (batch, 24, 1, height, width):
                raise ValueError('Full first-frame reference must be [B,24,1,30,52] or None')
        if memory4 is not None:
            raise ValueError('Static scene mode does not accept RepEncoder memory')
        if position_origin is not None:
            raise ValueError('Static scene mode uses fixed local temporal positions')
        if scene_history is None:
            scene_history = [None]*batch
        elif isinstance(scene_history, dict):
            scene_history = [scene_history]
        if len(scene_history) != batch:
            raise ValueError('Need zero or one full scene reference per sample')
        targets = ([int(condition['block_index']) for condition in current] if block_index is None
                   else torch.as_tensor(block_index).reshape(-1).expand(batch).tolist())
        first_blocks = [index-count for index in targets]
        if min(first_blocks) < 0:
            raise ValueError('Recent-history positions cannot precede the supplied cache timeline')
        first_frame = None if first_frame is None else first_frame.to(noisy.device)
        packed = []
        for sample in range(batch):
            window = [dict(condition) for condition in [*previous[sample], current[sample]]]
            if any(condition.get('memory_references') or condition.get('memory_pool') for condition in window):
                raise ValueError('Entity/background memory supplements are not scene-memory inputs')
            for condition in window:
                for key in ('boxes', 'audio'):
                    condition[key] = condition[key].to(noisy.device)
            references = _scene_references(first_frame, sample, height, width)
            reference = scene_history[sample]
            if reference is not None and reference.get('reference_kind') == 'static_scene_blocks':
                history = reference['blocks']
                if len(history) not in (1, 2) or len({ref['source_block'] for ref in history}) != len(history):
                    raise ValueError('Need one or two distinct historical blocks')
                for slot, ref in enumerate(history):
                    if (ref.get('reference_kind') != 'static_scene_block'
                            or ref.get('group') != -1 or ref.get('block') != -3+slot
                            or (ref.get('latent_t'), ref.get('latent_h'), ref.get('latent_w')) != (5, 30, 52)
                            or not 0 <= ref['source_block'] < targets[sample]-1
                            or ref['rows'].shape != (1950, 96)
                            or not torch.isfinite(ref['rows']).all() or 'keep' in ref):
                        raise ValueError('Need complete nonrecent historical blocks, without instance masks')
                    references.append(dict(ref, rows=ref['rows'].to(noisy.device)))
            elif reference is not None:
                if (reference.get('reference_kind') != 'static_scene_history'
                        or reference.get('group') != -1 or reference.get('block') != -2
                        or not 0 <= reference['source_block'] < targets[sample]-1
                        or not 0 <= reference['source_slot'] < 5
                        or (reference['source_block'] == 0 and reference['source_slot'] == 0)
                        or reference['rows'].shape != (390, 96)
                        or not torch.isfinite(reference['rows']).all()
                        or 'keep' in reference):
                    raise ValueError('Need one complete nonrecent historical latent, without instance masks')
                references.append(dict(reference, rows=reference['rows'].to(noisy.device)))
            if references:
                window[0]['memory_references'] = references
            packed.append(window)
        clean_history = clean_history.to(noisy)
        # Native masks exclude current clean and every other block's noisy stream.
        # Real clean history never attends to noisy streams, so no indirect path exists.
        clean = torch.cat((clean_history, torch.zeros_like(noisy)), dim=2)
        full_noisy = torch.cat((torch.zeros_like(clean_history), noisy), dim=2)
        # Keep current/previous positions bounded; original source times stay in audit metadata.
        # Reference blocks -1/-2 are distinct visibility slots, not physical timestamps.
        # Dropping previous content must not turn a continuation into the opening block.
        local_starts = [1 if count == 0 and target > 0 else 0 for target in targets]
        prediction = self.generator(packed[0] if batch == 1 else packed, full_noisy, t,
            t if r is None else r, clean=clean, block_index=local_starts, position_origin=None)
        return prediction[:, :, -5:]


def load_h3_scene_model(model_root, *, rank=128, max_additional_tokens=512, max_objects=512,
                        prune_unused_scene_streams=False):
    """Load the pinned H3 base with the box-conditioning adapters from native_h3/model.py."""
    path = STAGE1_SOURCE/'model.py'
    if str(STAGE1_SOURCE) not in sys.path:
        sys.path.insert(0, str(STAGE1_SOURCE))
    name = '_jit_world_stage1_model'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    generator = module.load_model(model_root, 'stage_1', rank,
        max_additional_tokens=max_additional_tokens, max_objects=max_objects,
        prune_unused_scene_streams=prune_unused_scene_streams)
    return H3SceneModel(generator)


__all__ = ['H3SceneModel', 'load_h3_scene_model']
