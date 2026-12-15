"""Right-handed camera and object coordinate transforms."""

import math

import numpy as np

from app.runtime.world_runtime import CameraState
from app.utils.math_utils import FloatArray, normalize


def camera_basis(yaw_deg: float, pitch_deg: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Build camera right, up, forward vectors in world coordinates."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    forward = normalize(np.array([
        math.sin(yaw) * math.cos(pitch),
        math.cos(yaw) * math.cos(pitch),
        math.sin(pitch),
    ], dtype=np.float64))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = normalize(np.cross(forward, world_up))
    up = normalize(np.cross(right, forward))
    return right, up, forward


def points_world_to_camera(points_world: FloatArray, camera: CameraState) -> FloatArray:
    """Transform an N-by-3 world point array into camera coordinates."""
    right, up, forward = camera_basis(camera.yaw, camera.pitch)
    delta = np.asarray(points_world, dtype=np.float64) - camera.position
    return np.column_stack((delta @ right, delta @ up, delta @ forward))


def rotation_matrix_yaw_pitch_roll(yaw_deg: float, pitch_deg: float, roll_deg: float) -> FloatArray:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll) for object local axes."""
    yaw, pitch, roll = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return (rz @ ry @ rx).astype(np.float64)
