import argparse
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import bootstrap  # noqa: F401  (adds the bundled sources to sys.path)
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel

from block_conditions import align_live_tracks, encode_condition_block
from camera_history import POLICY, camera_from_world_annotation, select_blocks
from diffsynth.models.minimax_h3_dit import pack_audio
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig
from infer import load_student, sample_block
from parallel.codec import IncrementalDecode, install_mixed_tiles
from parallel.fast_preprocess import install as install_preprocess
from parallel.parallel_encoder import encode_tiles, install as install_parallel_encoder
from parallel.sp_cache import install as install_attention_cache
from prepare import aligned_camera, load_recording
from prepare_data import encode_boxes, encode_labels, load_encoders
from scene_history import full_block_reference
from solarwm.backends.minimax_h3.distributed import init_sequence_parallel
from stream_fragments import FragmentWriter, atomic_json


def opening_conditions(args, request, reference, device):
    pipe = load_encoders(args.model_root, device)
    for name in ('text_encoder', 'video_vae', 'audio_vae'):
        getattr(pipe, name).eval().requires_grad_(False)
    with Image.open(reference) as image:
        if image.size != (832, 480):
            raise ValueError('The first frame must be 832 by 480')
        rgb = pipe.preprocess_video([image.convert('RGB')]*124, torch_dtype=torch.float32,
                                    min_value=0, device=device)
    first = pipe.video_vae.encode_video(rgb, dtype=pipe.torch_dtype)[:, :, :1].float().cpu()
    del rgb
    silence = torch.zeros(2, 800*round(124/24*40), device=device)
    audio = pack_audio(pipe.audio_vae.encode_audio(silence, dtype=pipe.torch_dtype)).cpu()
    pipe.audio_vae = None
    labels = encode_labels(pipe, [obj['description'] for obj in request['objects']])
    return pipe, first, audio, labels


def wait_for_input(path):
    while not path.is_file():
        sleep(.05)
    return json.loads(path.read_text())


@torch.inference_mode()
def run(args, device):
    init_sequence_parallel(dist.get_world_size())
    is_main = dist.get_rank() == 0
    torch.set_num_threads(2)
    torch.manual_seed(42)
    live = args.live_session
    camera = None
    if live is not None:
        session = json.loads((live/'session.json').read_text())
        world = session['world']
        request = dict(request_id=world['world_id'], prompt=world['world_prompt'],
                       objects=[], video_frames=session['blocks']*17)
        reference = live/'first-frame.png'
        live_frames, live_poses = [], []
    else:
        request, annotation, paths, track_ids = load_recording(args.recording)
        camera = aligned_camera(request, paths['annotation'])
        reference = paths['reference_image']
    frame_count = request['video_frames']
    blocks = frame_count//17
    opening = [None, None]
    if is_main:
        pipe, first, audio, labels = opening_conditions(args, request, reference, device)
        vae = pipe.video_vae
        install_parallel_encoder(vae)
        install_preprocess(pipe)
        opening = [first, sum(len(embedding) for embedding, _ in labels)]
        args.output.mkdir(parents=True, exist_ok=False)
    else:
        weights = args.model_root/'Ref2VA/video_vae/source/model.safetensors'
        vae = MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch.float32, device=device,
            model_configs=[ModelConfig(path=str(weights))], processor_config=None
        ).video_vae.eval().requires_grad_(False)

    decoder = IncrementalDecode(vae)
    install_mixed_tiles(vae, batch=20, parallel=True)
    dist.broadcast_object_list(opening, device=device)
    first, label_tokens = opening
    model, cfg, checkpoint = load_student(args.model_root, args.checkpoint, device, label_tokens)
    reset_cache = install_attention_cache(model, prepared=True, compact=True, segmented=True)
    rng = torch.Generator(device=device).manual_seed(42)
    generated, selections, timings, started_at = [], [], [], []
    previous_condition = None
    overlap = None
    dist.barrier(device_ids=[device.index])
    if is_main:
        writer = FragmentWriter(args.output/'stream', fps=24, total_frames=frame_count,
                                lookahead=0 if live is not None else 1)

    for block in range(blocks):
        if live is not None:
            latest = wait_for_input(live/'inputs'/f'{block:03}.json')
            if latest.get('finish'):
                break
        began = perf_counter()
        started_at.append(began)
        condition = [None, None] if live is not None else [None]
        start = block*17
        if is_main:
            if live is not None:
                frames = latest['frames']
                if latest['block'] != block or [frame['frame_index'] for frame in frames] != list(range(start,start+17)):
                    raise ValueError('Live frame IDs must match the requested block')
                tracks = latest['descriptions']
                track_ids = sorted(tracks)
                labels = encode_labels(pipe, [tracks[key] for key in track_ids])
                if len(track_ids) > 512 or sum(len(item[0]) for item in labels) > 512:
                    raise ValueError('This live view exceeds the object or label capacity')
                live_frames.extend(frames)
                annotation_path = args.output/'live-annotation.json'
                atomic_json(annotation_path, dict(fps=24, frames=live_frames))
                condition[1] = camera_from_world_annotation(annotation_path,
                    recording_id=request['request_id'], frames=start+17, fps=24)['c2w'][-17:]
            else:
                frames = annotation['frames'][start:start+17]
            def encode(frames, audio, audio_t):
                return encode_boxes(pipe, frames, request['prompt'], audio, audio_t, first_window_only=True)

            condition[0] = encode_condition_block(frames, track_ids,
                {'audio': audio, 'audio_t': 1.}, encode, labels, list(range(start, start+17)), block,
                stable_colors=live is not None)
        else:
            encode_tiles(vae)
        dist.broadcast_object_list(condition, device=device)
        if live is not None:
            live_poses.extend(condition[1])
            import numpy as np
            camera = {'c2w': np.asarray(live_poses)}
        conditioned = perf_counter()
        selected, selection = select_blocks(camera, block)
        references = [full_block_reference(generated[i][0], i, slot) for slot, i in enumerate(selected)]
        memory = dict(reference_kind='static_scene_blocks', blocks=references) if references else None
        previous = generated[-1] if generated else torch.empty(1, 24, 0, 30, 52)
        current_condition = condition[0]
        previous_conditions = [previous_condition] if previous_condition is not None else []
        if live is not None and previous_conditions:
            history_condition, current_condition = align_live_tracks(previous_condition, current_condition)
            previous_conditions = [history_condition]
        reset_cache()
        current = sample_block(model, first, current_condition, previous, previous_conditions, memory, rng, cfg)
        generated.append(current.cpu())
        previous_condition = condition[0]
        denoised = perf_counter()
        selection.update(applied=bool(references), memory_indices=selected, history_source='student_generated')
        selections.append(selection)
        rgb_timings = []
        windows = []
        if live is None and block:
            windows.append((block-1, generated[-2].to(device), current[:, :, :2]))
        if live is not None or block == blocks-1:
            windows.append((block, current, current[:, :, -1:].expand(-1, -1, 2, -1, -1)))
        for index, latent, following in windows:
            decode_began = perf_counter()
            with torch.autocast('cuda', dtype=torch.float16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                rgb, overlap = decoder.window(latent, following, overlap)
            if is_main:
                pixels = (rgb[0].clamp(0, 1)*255).round().byte().permute(1, 2, 3, 0).contiguous().cpu().numpy()
                decoded = perf_counter()
                writer.append(pixels)
                rgb_timings.append(dict(block=index, decode_seconds=decoded-decode_began,
                                        ready_seconds=perf_counter()-started_at[index]))
        if is_main:
            timings.append(dict(block=block, condition_seconds=conditioned-began, denoise_seconds=denoised-conditioned,
                                iteration_seconds=perf_counter()-began, rgb=rgb_timings))
            atomic_json(args.output/'status.json', dict(status='generating', blocks=block+1, total_blocks=blocks))
            print(f'Generated block {block+1}/{blocks}', flush=True)
    if is_main:
        writer.finish(args.output/'generated.mp4', early=len(generated) < blocks)
        atomic_json(args.output/'RUN.json', dict(checkpoint, frames=writer.frames, fps=24, seed=42,
            retrieval_policy=POLICY, history_source='student_generated', history_selection=selections))
        atomic_json(args.output/'TIMING.json', timings)
        atomic_json(args.output/'status.json', dict(status='complete', blocks=len(generated), total_blocks=writer.total_blocks))


def main():
    parser = argparse.ArgumentParser(description='Distributed blockwise DMD inference')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--recording', type=Path)
    inputs.add_argument('--live-session', type=Path)
    for name in ('model-root', 'checkpoint', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('WORLD_SIZE') != '4' or os.environ.get('LOCAL_WORLD_SIZE') != '4':
        parser.error('Run distributed inference with four local workers')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group(backend='nccl')
    try:
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
