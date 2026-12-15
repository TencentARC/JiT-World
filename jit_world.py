"""Plan a box world with DeepSeek and render it with Generated History DMD."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'world'))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


@contextmanager
def video_writer(path):
    path = Path(path)
    temp = path.with_name(path.stem+'.partial.mp4')
    process = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', '832x480', '-r', '24', '-i', '-', '-an',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(temp)], stdin=subprocess.PIPE)
    try:
        yield process.stdin
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError('ffmpeg failed: '+str(path))
        temp.replace(path)
    finally:
        if process.poll() is None:
            process.stdin.close()
            process.terminate()
            process.wait()


def verify_video(path, frames):
    result = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams',
        'v:0', '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames',
        '-of', 'json', str(path)], check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)['streams'][0]
    if (stream['width'], stream['height'], stream['r_frame_rate'], int(stream['nb_read_frames'])) != (832, 480, '24/1', frames):
        raise ValueError('Video does not match the recorded timeline: '+str(path))
    return stream


def opening_prompt(prompt, objects, descriptions):
    constraints = json.dumps([dict(track_id=o['track_id'], description=descriptions[o['track_id']],
        xyxy=[round(float(v),6) for v in o['xyxy']]) for o in objects],ensure_ascii=False)
    return ('Create one photorealistic first frame from this 3D guide. '
        'The colored cuboids are spatial placeholders, not the final object shapes. Replace each placeholder with the named real object. '
        'Preserve camera, object identities, projected bounds, placement, scale and occlusion; do not retain solid cuboid faces where the named object is a person, bench, tree or cart. '
        'Render a complete edge-to-edge environment, not isolated objects on a white studio backdrop. '
        'For outdoor scenes, the empty upper guide region is sky: render natural sky consistent with the stated weather and lighting, '
        'and continuous ground meeting the horizon. Keep distant scene objects at their projected positions; '
        'do not invent buildings, trees, people or props to fill empty regions. No blank canvas or unrendered white background. '
        'No boxes, labels or text. Scene: '+prompt+'\nNormalized visible rectangles:\n'+constraints+'\n')


def record(scenario, output, progress=lambda **_: None, *, on_opening_view=None, fast_projection=False):
    """Record the world and its visible boxes along the planned camera path."""
    import numpy as np
    from PIL import Image
    from app.schema.world import WorldConfig
    from app.runtime.world_runtime import WorldRuntime
    from app.renderer.visible_boxes import render_visible
    from app.runtime.box_export import frame_metadata

    blocks = scenario.get('blocks', 7)
    if type(blocks) is not int or not 1 <= blocks <= 120:
        raise ValueError('blocks must be an integer from 1 to 120 (17 frames each)')
    count = blocks*17
    prompt = scenario.get('prompt', '').strip()
    if not prompt:
        raise ValueError('Provide the scene/video prompt')
    config = WorldConfig.model_validate(scenario['world'])
    config.camera_start.display_resolution = config.camera_start.render_resolution = (832, 480)
    world = WorldRuntime.from_config(config)
    camera = world.initial_camera()
    poses = scenario['camera_path']
    if len(poses) != count:
        raise ValueError('camera_path must contain exactly blocks * 17 poses')
    for pose in poses:
        if (len(pose['position']) != 3 or not all(math.isfinite(v) for v in pose['position'])
                or not all(math.isfinite(pose.get(k, 0)) for k in ('yaw', 'pitch', 'roll'))
                or pose.get('roll', 0) != 0):
            raise ValueError('Provide finite 3D camera poses; this renderer supports yaw/pitch, roll=0')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    progress(stage='world', status='running')
    frames, descriptions = [], dict(scenario.get('descriptions', {}))
    write_json(output/'scenario.json', scenario)
    write_json(output/'layout.json', {'world': world.config.model_dump(mode='json')})
    restore_projection = None
    try:
        if fast_projection:
            from renderer.parallel.fast_visibility import install
            restore_projection = install()
        with video_writer(output/'world.mp4') as video, (output/'world_frames.jsonl').open('w') as states:
            for index, pose in enumerate(poses):
                camera.position = np.asarray(pose['position'], dtype=np.float64)
                camera.yaw, camera.pitch = pose.get('yaw', camera.yaw), pose.get('pitch', camera.pitch)
                objects, view = render_visible(world, camera)
                for obj in objects:
                    description = obj['category'] if obj['track_id'].startswith('terrain:') else obj['source_category']
                    descriptions.setdefault(obj['track_id'], description.replace('_', ' '))
                if index == 0:
                    if not objects:
                        raise ValueError('The first frame contains no visible object; adjust the camera before image generation')
                    view['image'].save(output/'guide.png')
                    Image.fromarray(view['instance_ids'].astype(np.uint16)).save(output/'reference_regions.png')
                    region_tracks = view['object_ids']
                    text = opening_prompt(prompt, objects, descriptions)
                    (output/'reference_prompt.txt').write_text(text)
                    if on_opening_view is not None:
                        on_opening_view(output/'guide.png', text)
                video.write(view['image'].tobytes())
                frames.append(dict(frame_index=index, time_seconds=index/24, objects=objects,
                                   **frame_metadata(camera)))
                states.write(json.dumps(dict(frame_index=index, world=world.config.model_dump(mode='json')),
                                        ensure_ascii=False)+'\n')
                if index % 17 == 0:
                    progress(stage='world', status='running', recorded_frames=index+1, total_frames=count)
        write_json(output/'final_world.json', world.config.model_dump(mode='json'))
    finally:
        if restore_projection is not None:
            restore_projection()
    ids = sorted({obj['track_id'] for frame in frames for obj in frame['objects']})
    padded = frames + [dict(deepcopy(frames[-1]), frame_index=count+i,
                           time_seconds=(count+i)/24, padding=True) for i in range(5)]
    annotation = dict(schema='jit-world-live-boxes-v1', width=832, height=480, fps=24,
        source='offline_agent_world', bbox_semantics='visible_pixels_after_depth_test', frames=padded)
    write_json(output/'annotation.json', annotation)
    write_json(output/'camera_path.json', poses)
    sys.path.insert(0, str(ROOT/'renderer/encoders'))
    from grounding import box_conditions
    with video_writer(output/'boxes.mp4') as video:
        for start in range(0, count, 17):
            images, _ = box_conditions({'frames': frames[start:start+17]}, ids, color_seed=42)
            for image in images:
                video.write(image.tobytes())
    request = dict(schema='jit-world-request-v1', request_id=output.name,
        prompt=prompt, objects=[dict(track_id=i, description=descriptions[i]) for i in ids],
        annotation='annotation.json', reference_image='reference/reference.png',
        seed=42, fps=24, width=832, height=480, video_frames=count, blocks=blocks)
    write_json(output/'request.json', request)
    write_json(output/'reference_layout.json', {**annotation, 'request_objects': request['objects'],
        'regions_file': 'reference_regions.png', 'region_tracks': region_tracks})
    checks = {name: verify_video(output/name, count) for name in ('world.mp4', 'boxes.mp4')}
    write_json(output/'WORLD_READY.json', dict(frames=count, padding_frames=5, fps=24,
        tracks=ids, seed=42, videos=checks))
    progress(stage='world_ready', status='complete', recorded_frames=count, total_frames=count)
    return output/'request.json'


def prepare_deepseek(description, output, blocks, progress, *, record_only=False, fast_projection=False):
    """Plan a scene, then record it while GPT Image generates the first frame."""
    from deepseek_world import plan
    from renderer.gpt_image import generate_first_frame
    from renderer.reference_review import attach_first_frame

    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    if not record_only and not os.environ.get('OPENROUTER_API_KEY'):
        raise RuntimeError('Set OPENROUTER_API_KEY to generate the first frame with GPT Image')
    progress(stage='planning', status='running')
    scenario = plan(description, blocks)
    recording = output/'recording'
    if record_only:
        record(scenario, recording, progress=progress, fast_projection=fast_projection)
        return recording

    first_frame = None
    with ThreadPoolExecutor(max_workers=1) as images:
        def start_image(guide, text):
            nonlocal first_frame
            first_frame = images.submit(generate_first_frame, guide, text)

        def recording_progress(**event):
            if event['stage'] != 'world_ready':
                progress(**event)

        record(scenario, recording, progress=recording_progress,
               on_opening_view=start_image, fast_projection=fast_projection)
        progress(stage='reference', status='running')
        image, provenance = first_frame.result()
    attach_first_frame(recording, BytesIO(image), provenance=provenance)
    progress(stage='exploration_ready', status='complete')
    return recording


def renderer_processes(config):
    processes = config.get('renderer', {}).get('processes', 1)
    if type(processes) is not int or processes not in (1, 4):
        raise ValueError('Set renderer.processes to 1 or 4')
    return processes


def renderer_config(config):
    renderer = config.get('renderer', {})
    renderer_processes(config)
    for key in ('model_root', 'dmd_checkpoint'):
        path = renderer.get(key)
        if not path or not Path(path).exists():
            raise FileNotFoundError(f'Set renderer.{key} in your configuration to an existing path')
    return renderer


def render(recording, config, progress=lambda **_: None, *, output=None, first_frame=None):
    recording = Path(recording).resolve()
    request_path = recording/'request.json'
    if not request_path.is_file():
        raise ValueError('Use a completed recording or a packaged example containing request.json')
    renderer = renderer_config(config)
    target = Path(output).resolve() if output is not None else recording/'render'
    if target.exists():
        raise FileExistsError(target)
    from renderer.reference_review import attach_first_frame, require_generated_reference, require_reference_review
    if first_frame is not None:
        attach_first_frame(recording, first_frame)
    attached = (recording/'reference/REFERENCE_COMPLETE.json').is_file()
    if attached:
        require_generated_reference(recording, recording/'reference/reference.png')
    else:
        require_reference_review(recording)
    target.mkdir(parents=True, exist_ok=False)
    python = sys.executable
    if renderer_processes(config) == 4:
        commands = [('video', [python, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=4',
            str(ROOT/'renderer/parallel_infer.py'), '--recording', str(recording),
            '--checkpoint', renderer['dmd_checkpoint'], '--model-root', renderer['model_root'],
            '--output', str(target/'video')])]
    else:
        conditioning = [python, str(ROOT/'renderer/prepare.py'), '--recording', str(recording),
            '--model-root', renderer['model_root'], '--output', str(target/'conditions.pt')]
        if attached:
            conditioning.append('--generated-reference')
        commands = [
            ('conditioning', conditioning),
            ('video', [python, str(ROOT/'renderer/infer.py'), '--conditions', str(target/'conditions.pt'),
                '--checkpoint', renderer['dmd_checkpoint'], '--model-root', renderer['model_root'],
                '--output', str(target/'video')]),
            ('decode', [python, str(ROOT/'renderer/decode.py'), '--model-root', renderer['model_root'],
                '--output', str(target/'video')])]
    environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', DIFFSYNTH_SKIP_DOWNLOAD='True')
    environment.setdefault('DIFFSYNTH_ATTENTION_IMPLEMENTATION', 'torch')
    for stage, command in commands:
        progress(stage=stage, status='running')
        write_json(target/'status.json', dict(stage=stage, status='running'))
        try:
            with (target/(stage+'.log')).open('w') as log:
                subprocess.run(command, check=True, env=environment, stdout=log, stderr=subprocess.STDOUT)
        except Exception as error:
            write_json(target/'status.json', dict(stage=stage, status='failed', error=str(error)))
            raise
    frames = json.loads(request_path.read_text())['video_frames']
    verify_video(target/'video/generated.mp4', frames)
    write_json(target/'status.json', dict(stage='complete', status='complete'))
    progress(stage='complete', status='complete')


def main():
    parser = argparse.ArgumentParser(description='Plan JiT-World scenes with DeepSeek and render them with Generated History DMD')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('deepseek', help='plan a world and camera path from a description, then render it')
    p.add_argument('--description', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--blocks', type=int, default=7)
    p.add_argument('--config', type=Path)
    preparation = p.add_mutually_exclusive_group()
    preparation.add_argument('--prepare-only', action='store_true')
    preparation.add_argument('--record-only', action='store_true')
    p = commands.add_parser('render', help='render a prepared recording with the DMD checkpoint')
    p.add_argument('--recording', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--first-frame', type=Path)
    p = commands.add_parser('deepseek-live', help='serve a streaming 3D Box world driven by player position')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=8767)
    loop = commands.add_parser('closed-loop', help='construct and render a live box world')
    phases = loop.add_subparsers(dest='phase', required=True)
    p = phases.add_parser('prepare', help='prepare the opening view and image guide')
    p.add_argument('--description', type=Path, required=True)
    p.add_argument('--blocks', type=int, choices=range(4,121), default=7, metavar='4–120')
    p.add_argument('--session', type=Path, required=True)
    p = phases.add_parser('world', help='apply camera inputs and project the current world')
    p.add_argument('--session', type=Path, required=True)
    p = phases.add_parser('render', help='render the projected boxes as they arrive')
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = phases.add_parser('view', help='view the live video and steer with the keyboard')
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=8768)
    args = parser.parse_args()
    if args.command == 'deepseek-live':
        from box_stream.service import serve
        serve(args.output, args.port)
        return
    if args.command == 'closed-loop':
        if args.phase == 'prepare':
            from box_stream.loop import prepare
            prepare(args.session, args.description.read_text().strip(), args.blocks)
        elif args.phase == 'world':
            from box_stream.loop import run_world
            run_world(args.session)
        elif args.phase == 'view':
            from box_stream.viewer import view
            view(args.session, args.output, args.port)
        else:
            config = json.loads(args.config.read_text())
            renderer = renderer_config(config)
            if renderer_processes(config) != 4:
                parser.error('Set renderer.processes to the distributed renderer configuration')
            if not (args.session/'first-frame.png').is_file():
                parser.error('Provide the opening image as first-frame.png in the session directory')
            subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=4',
                str(ROOT/'renderer/parallel_infer.py'), '--live-session', str(args.session),
                '--model-root', renderer['model_root'], '--checkpoint', renderer['dmd_checkpoint'],
                '--output', str(args.output)], check=True)
        return
    config = json.loads(args.config.read_text()) if args.config else {}
    fast_projection = renderer_processes(config) == 4
    report = lambda **value: print(json.dumps(value, ensure_ascii=False), flush=True)
    if args.command == 'render':
        render(args.recording, config, report, output=args.output, first_frame=args.first_frame)
        return
    render_after_preparation = not (args.prepare_only or args.record_only)
    if render_after_preparation:
        renderer_config(config)
    recording = prepare_deepseek(args.description.read_text().strip(), args.output, args.blocks, report,
                                 record_only=args.record_only, fast_projection=fast_projection)
    if render_after_preparation:
        render(recording, config, report, output=args.output/'render')


if __name__ == '__main__':
    main()
