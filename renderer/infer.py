import argparse
from pathlib import Path

import bootstrap  # noqa: F401  (adds the bundled sources to sys.path)
import torch
from recording_dmd import DMDConfig, rollout
from solarwm.backends.minimax_h3.distributed import init_sequence_parallel
from world_scene_archive import SceneArchive, atomic_json, validate_case
from camera_history import POLICY


SCHEMA = 'h3-recording-single-block-dmd-v1'
STUDENT_UPDATES = {1600: 320, 3000: 600}


def checkpoint_student(saved):
    updates = STUDENT_UPDATES.get(saved.get('step'))
    if (saved.get('schema') != SCHEMA or updates is None or saved.get('student_updates') != updates
            or saved.get('configuration', {}).get('history_mode') != 'student_generated'):
        raise ValueError('Set renderer.dmd_checkpoint to Generated History step 1600 or step 3000')
    cfg = DMDConfig(**saved['configuration']['dmd'])
    if (cfg.denoising_steps, cfg.shift, cfg.noise_probability, cfg.saturation_probability) != (4, 3, 0, 0):
        raise ValueError('Generated History checkpoint sampling configuration does not match the release')
    return cfg, saved['roles']['adapters']['student']


def sample_block(model, first, condition, previous, previous_conditions, memory, rng, cfg):
    item = dict(target=torch.empty(1, 24, 5, 30, 52), conditions=[condition],
        clean_history=previous, clean_history_conditions=previous_conditions,
        first_frame=first, scene_history=memory)
    return rollout(model, item, rng, cfg, exit_index=cfg.denoising_steps-1).clean


def generate_block(model, case, archive, rng, cfg):
    block = archive.count
    previous, previous_conditions, memory, selection = archive.inputs(block)
    current = sample_block(model, case['first_frame'], case['conditions'][block],
                           previous, previous_conditions, memory, rng, cfg)
    return current, selection


def load_student(model_root, checkpoint, device, label_tokens):
    from h3_scene_model import load_h3_scene_model

    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg, weights = checkpoint_student(saved)
    model = load_h3_scene_model(model_root, rank=128, max_objects=512, max_additional_tokens=max(512, label_tokens),
        prune_unused_scene_streams=True).to(device)
    expected = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if weights.keys() != expected.keys() or any(weights[name].shape != param.shape or
            not torch.isfinite(weights[name]).all() for name, param in expected.items()):
        raise ValueError('DMD student weights do not match the release model')
    model.load_state_dict(weights, strict=False)
    metadata = dict(checkpoint_step=saved['step'], student_updates=saved['student_updates'])
    return model.eval().requires_grad_(False), cfg, metadata


@torch.inference_mode()
def run(args, device):
    init_sequence_parallel()
    torch.manual_seed(42)
    case = validate_case(torch.load(args.conditions, map_location='cpu', weights_only=True))
    if case['retrieval_policy'] != POLICY:
        raise ValueError('Camera-retrieved generated history requires aligned camera conditions')
    args.output.mkdir(parents=True, exist_ok=False)
    model, cfg, checkpoint = load_student(args.model_root, args.checkpoint, device,
        max(sum(c['text_lengths'][1:]) for c in case['conditions']))

    archive = SceneArchive(args.output/'history', case)
    rng = torch.Generator(device=device).manual_seed(42)
    blocks = len(case['conditions'])
    for block in range(blocks):
        current, selection = generate_block(model, case, archive, rng, cfg)
        if not torch.isfinite(current).all():
            raise FloatingPointError('Nonfinite generated block')
        archive.append(current, rng.get_state(), selection)
        atomic_json(args.output/'status.json', dict(status='generating', blocks=block+1, total_blocks=blocks))
    video = torch.cat([archive.read(index)['video'] for index in range(blocks)], dim=2)
    metadata = dict(checkpoint, seed=42, frames=blocks*17,
        fps=24, history_source='student_generated', retrieval_policy=case['retrieval_policy'],
        history_selection=[archive.read(index)['selection'] for index in range(blocks)])
    path = args.output/'latents.pt'
    torch.save(dict(video=video, metadata=metadata), path.with_suffix('.partial'))
    path.with_suffix('.partial').replace(path)
    atomic_json(args.output/'LATENTS_COMPLETE.json', metadata)


def main():
    parser = argparse.ArgumentParser(description='Render with Generated History DMD and camera retrieval')
    for name in ('conditions', 'checkpoint', 'model-root', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if args.checkpoint.suffix != '.pt':
        parser.error('Use a completed DMD .pt checkpoint')
    if not torch.cuda.is_available():
        parser.error('This video runtime requires a compatible PyTorch environment')
    run(args, torch.device('cuda', torch.cuda.current_device()))


if __name__ == '__main__':
    main()
