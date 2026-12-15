"""Completed-block archive: only the selected full latent is loaded for retrieval."""
import json
from pathlib import Path
import torch
from scene_history import full_block_reference
from camera_history import POLICY as CAMERA_POLICY, validate_camera, select_blocks


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def validate_case(case):
    conditions = case['conditions']
    if case.get('retrieval_policy') != CAMERA_POLICY or not case.get('recording_id'):
        raise ValueError('Need the camera-retrieval history policy and a recording identity')
    first = case['first_frame']
    if not conditions or first.shape != (1, 24, 1, 30, 52) or not torch.isfinite(first).all() or case['fps'] <= 0:
        raise ValueError('Need complete route conditions and finite first frame')
    objects = len(conditions[0]['text_lengths'])-1
    for block, condition in enumerate(conditions):
        if condition['block_index'] != block or len(condition['text_lengths'])-1 != objects:
            raise ValueError('Need continuous block indices and stable object columns')
    case['camera'] = validate_camera(case['camera'], frames=17*len(conditions),
        fps=case['fps'], recording_id=case['recording_id'])
    return case


class SceneArchive:
    def __init__(self, directory, case):
        self.root, self.case = Path(directory), validate_case(case)
        self.root.mkdir(parents=True, exist_ok=True)
        files = sorted(self.root.glob('block-*.pt'))
        if [p.name for p in files] != [f'block-{i:06d}.pt' for i in range(len(files))]:
            raise ValueError('Completed archive has a gap; do not reset its history')
        self.count = len(files)

    def read(self, block):
        value = torch.load(self.root/f'block-{block:06d}.pt', map_location='cpu', weights_only=True)
        if value['block'] != block or value['video'].shape != (1, 24, 5, 30, 52):
            raise ValueError('Completed block metadata/shape differs from index')
        return value

    def inputs(self, block):
        if block != self.count:
            raise ValueError('Retrieve only for the next unfinished block')
        previous = self.read(block-1)['video'] if block else torch.empty(1, 24, 0, 30, 52)
        previous_conditions = [self.case['conditions'][block-1]] if block else []
        selected, selection = select_blocks(self.case['camera'], block)
        references = [full_block_reference(self.read(i)['video'][0], i, slot) for slot, i in enumerate(selected)]
        reference = dict(reference_kind='static_scene_blocks', blocks=references) if references else None
        selection.update(applied=bool(references), token_count=1950*len(references),
            history_source='student_generated', memory_indices=selected)
        return previous, previous_conditions, reference, selection

    def append(self, video, rng_state, selection):
        if video.shape != (1, 24, 5, 30, 52) or not torch.isfinite(video).all():
            raise ValueError('Only complete finite generated blocks can enter history')
        path = self.root/f'block-{self.count:06d}.pt'
        if path.exists():
            raise FileExistsError(path)
        temporary = path.with_suffix('.partial')
        torch.save(dict(block=self.count, video=video.detach().cpu(),
                        generator_rng_state=rng_state.cpu(), selection=selection), temporary)
        temporary.replace(path)
        self.count += 1
