"""Encode the recorded controls and newly generated first frame for DMD."""
import argparse
import json
from pathlib import Path
import bootstrap  # noqa: F401  (adds the bundled sources to sys.path)
from camera_history import POLICY, camera_from_world_annotation


def load_recording(directory):
    directory = Path(directory).resolve()
    request = json.loads((directory/'request.json').read_text())
    if request.get('schema') != 'jit-world-request-v1':
        raise ValueError('Unsupported world recording schema')
    if any(request.get(k) != v for k, v in dict(width=832, height=480, fps=24, seed=42).items()):
        raise ValueError('DMD requires 832x480 at 24 FPS, seed 42')
    count = request['video_frames']
    if type(count) is not int or count < 17 or count % 17:
        raise ValueError('Need complete 17-frame blocks')
    paths = {key: (directory/request[key]).resolve() for key in ('annotation', 'reference_image')}
    if any(not path.is_relative_to(directory) or not path.is_file() for path in paths.values()):
        raise ValueError('Annotation and generated reference must exist inside the recording')
    ids = [obj['track_id'] for obj in request['objects']]
    if not 1 <= len(ids) <= 512 or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError('Need unique, nonempty stable object IDs, at most 512')
    if not request['prompt'].strip() or any(not obj['description'].strip() for obj in request['objects']):
        raise ValueError('Scene and object descriptions must not be empty')
    annotation = json.loads(paths['annotation'].read_text())
    if len(annotation['frames']) != count+5:
        raise ValueError('Need the full trajectory plus five repeated tail frames')
    for i, frame in enumerate(annotation['frames']):
        if frame['frame_index'] != i:
            raise ValueError('Frame sequence is not contiguous')
        seen = set()
        for obj in frame['objects']:
            a, b, c, d = obj['xyxy']
            if obj['track_id'] not in ids or obj['track_id'] in seen or not (0 <= a < c <= 1 and 0 <= b < d <= 1):
                raise ValueError('Invalid visible box or track ID')
            seen.add(obj['track_id'])
    if any(f['objects'] != annotation['frames'][count-1]['objects'] for f in annotation['frames'][count:]):
        raise ValueError('Padding must repeat the final control frame')
    return request, annotation, paths, ids


def aligned_camera(request, annotation_path):
    return camera_from_world_annotation(annotation_path, recording_id=request['request_id'],
                                        frames=request['video_frames'], fps=request['fps'])


def main():
    p = argparse.ArgumentParser(description='Encode the first frame and recorded box conditions')
    p.add_argument('--recording', type=Path, required=True)
    p.add_argument('--model-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--generated-reference', action='store_true')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    request, annotation, paths, ids = load_recording(args.recording)
    camera = aligned_camera(request, paths['annotation'])
    from reference_review import require_reference_review, require_generated_reference
    if args.generated_reference:
        require_generated_reference(args.recording, paths['reference_image'])
    else:
        require_reference_review(args.recording)
    import torch
    from PIL import Image
    from prepare_data import load_encoders, encode_boxes, encode_labels
    from block_conditions import encode_condition_block
    from diffsynth.models.minimax_h3_dit import pack_audio
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    image = Image.open(paths['reference_image']).convert('RGB')
    if image.size != (832, 480):
        raise ValueError('The generated reference must match the recorded resolution')
    with torch.inference_mode():
        pipe = load_encoders(args.model_root, device)
        for name in ('text_encoder', 'video_vae', 'audio_vae'):
            getattr(pipe, name).eval().requires_grad_(False)
        pipe.load_models_to_device(['video_vae'])
        rgb = pipe.preprocess_video([image]*124, torch_dtype=torch.float32, min_value=0, device=device)
        first = pipe.video_vae.encode_video(rgb, dtype=pipe.torch_dtype)[:, :, :1].float().cpu()
        del rgb
        pipe.load_models_to_device(['audio_vae'])
        audio = pack_audio(pipe.audio_vae.encode_audio(
            torch.zeros(2, 800*round(124/24*40), device=device), dtype=pipe.torch_dtype)).cpu()
        pipe.load_models_to_device(['text_encoder'])
        labels = encode_labels(pipe, [obj['description'] for obj in request['objects']])
        def encode(frames, audio, audio_t):
            return encode_boxes(pipe, frames, request['prompt'], audio, audio_t)
        conditions = []
        for block in range(request['video_frames']//17):
            start = block*17
            conditions.append(encode_condition_block(annotation['frames'][start:start+17], ids,
                dict(audio=audio, audio_t=1.), encode, labels, list(range(start, start+17)), block))
            print(json.dumps(dict(stage='conditioning', blocks=len(conditions))), flush=True)
        case = dict(first_frame=first, conditions=conditions, fps=24, track_ids=ids,
            recording_id=request['request_id'], retrieval_policy=POLICY,
            reference_source='provided_image' if args.generated_reference else 'reviewed_image',
            rgb_history_used=False, camera=camera)
        from world_scene_archive import validate_case
        validate_case(case)
        case['camera']['c2w'] = case['camera']['c2w'].tolist()
        temp = args.output.with_suffix('.partial')
        torch.save(case, temp)
        temp.replace(args.output)


if __name__ == '__main__':
    main()
