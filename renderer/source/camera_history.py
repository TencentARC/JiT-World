"""Select complete generated history blocks using aligned camera poses only."""
import json
from pathlib import Path

import numpy as np

POLICY = dict(mode='camera_generated_two_blocks_v4', history_blocks=2,
              selection='position_and_rotation', exclude_previous=True,
              max_view_angle_degrees=90., direction_gate='each_target_view_has_a_match',
              all_rejected_fallback='recent_nonprevious',
              single_eligible_fill='recent_unselected_nonprevious',
              representative_rgb_offsets=[0, 2, 6, 10, 14],
              missing_camera='error', history_source='student_generated')
SCHEMA = 'aligned-camera-history-v1'


def validate_camera(value, *, frames, fps, recording_id):
    if (value.get('schema') != SCHEMA or value.get('convention') != 'opencv_c2w'
            or value.get('recording_id') != recording_id
            or not np.isclose(value.get('fps', -1), float(fps))
            or not value.get('alignment_evidence')):
        raise ValueError('Camera identity, convention, FPS and alignment evidence are required')
    poses = np.asarray(value['c2w'], dtype=np.float64)
    ids = np.asarray(value['frame_ids'])
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < frames
            or ids.shape != (len(poses),) or not np.array_equal(ids, np.arange(len(poses)))):
        raise ValueError('Camera must explicitly cover consecutive video-local frame IDs')
    r = poses[:, :3, :3]
    if (not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(r), 1, atol=1e-3)):
        raise ValueError('Camera transforms must be finite rigid transforms')
    return dict(value, c2w=poses)


def select_blocks(camera, target_block, *, valid_frames=17):
    """Use current planned camera and strictly completed nonrecent history.

    shortcut: pose similarity does not measure occlusion; add geometry overlap
    when the training sources provide aligned scene geometry.
    """
    poses = camera['c2w']
    if target_block < 0 or not 1 <= valid_frames <= 17 or len(poses) < 17*target_block+valid_frames:
        raise ValueError('Target camera does not cover this block')
    candidates = np.arange(max(0, target_block-1))
    if not len(candidates):
        return [], dict(policy=POLICY, source_blocks=[], candidates=0)
    offsets = np.asarray(POLICY['representative_rgb_offsets'])
    query = poses[17*target_block + np.minimum(offsets, valid_frames-1)]
    history = poses[17*candidates[:, None] + offsets[None, :]]
    # Gate on the optical axis so camera roll alone cannot reject the same view.
    view_dot = np.einsum('qi,nhi->nqh', query[:, :3, 2], history[:, :, :3, 2])
    compatible = view_dot >= np.cos(np.deg2rad(POLICY['max_view_angle_degrees'])) - 1e-12
    eligible = compatible.any(axis=2).all(axis=1)
    selection = dict(policy=POLICY, candidates=len(candidates),
        eligible_candidates=int(eligible.sum()), rejected_by_direction=candidates[~eligible].tolist(),
        target_frame_ids=(17*target_block+np.minimum(offsets, valid_frames-1)).tolist())
    if not eligible.any():
        selected = candidates[-2:].tolist()
        return selected, dict(selection, source_blocks=selected, fallback='recent_nonprevious')
    candidates, history, compatible = candidates[eligible], history[eligible], compatible[eligible]
    # Excluded views must not affect either matching or the distance scale.
    distances = np.linalg.norm(query[None, :, None, :3, 3]-history[:, None, :, :3, 3], axis=-1)
    nonzero = distances[compatible & (distances > 0)]
    scale = float(np.median(nonzero)) if len(nonzero) else 1.
    rotation_dot = np.einsum('qij,nhij->nqh', query[:, :3, :3], history[:, :, :3, :3])
    angles = np.arccos(np.clip((rotation_dot-1)/2, -1, 1))
    scores = np.where(compatible, distances/scale + angles/np.pi, np.inf).min(axis=2).mean(axis=1)
    # On equal views prefer the more recent generated state, e.g. moving objects.
    ranked = sorted(range(len(candidates)), key=lambda i: (float(scores[i]), -int(candidates[i])))[:2]
    selected = sorted(int(candidates[i]) for i in ranked)
    if len(selected) == 1 and selection['rejected_by_direction']:
        recent = selection['rejected_by_direction'][-1]
        selected = sorted([*selected, recent])
        selection['recent_fill_blocks'] = [recent]
    return selected, dict(selection, source_blocks=selected, position_scale=scale,
        scores={str(int(candidates[i])): float(scores[i]) for i in ranked})


def camera_from_world_annotation(path, *, recording_id, frames, fps):
    """Use the exact rendered per-frame camera, converting image Y to OpenCV Y."""
    path = Path(path)
    data = json.loads(path.read_text())
    source = data['frames']
    if len(source) < frames or not np.isclose(data['fps'], fps):
        raise ValueError('World annotation and generated video lengths/FPS differ')
    poses = []
    for index, frame in enumerate(source[:frames]):
        if frame['frame_index'] != index:
            raise ValueError('World camera frame IDs must be consecutive')
        c = frame['camera']
        if c.get('roll', 0) != 0:
            raise ValueError('The source world renderer only implements zero camera roll')
        yaw, pitch = np.deg2rad([c['yaw'], c['pitch']])
        forward = np.array([np.sin(yaw)*np.cos(pitch), np.cos(yaw)*np.cos(pitch), np.sin(pitch)])
        right = np.cross(forward, [0., 0., 1.])
        if np.linalg.norm(right) < 1e-8:
            raise ValueError('World camera basis is undefined at the vertical pole')
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([right, -up, forward])
        pose[:3, 3] = c['position']
        poses.append(pose)
    value = dict(schema=SCHEMA, convention='opencv_c2w', recording_id=recording_id,
                 fps=fps, frame_ids=list(range(frames)), c2w=poses,
                 alignment_evidence=str(path.resolve()))
    return validate_camera(value, frames=frames, fps=fps, recording_id=recording_id)
