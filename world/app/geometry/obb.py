"""Oriented bounding box construction and local-frame axes."""

import numpy as np

from app.geometry.transforms import rotation_matrix_yaw_pitch_roll
from app.schema.object3d import ObjectConfig
from app.utils.math_utils import FloatArray

OBB_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def local_obb_corners(extent: tuple[float, float, float]) -> FloatArray:
    """Return the eight local OBB corners in the fixed edge-list order."""
    hx, hy, hz = np.asarray(extent, dtype=np.float64) / 2.0
    return np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)


def obb_world_corners(obj: ObjectConfig) -> FloatArray:
    """Transform an object's local OBB corners into world coordinates."""
    rotation = rotation_matrix_yaw_pitch_roll(
        obj.rotation.yaw, obj.rotation.pitch, obj.rotation.roll
    )
    return local_obb_corners(obj.extent_local) @ rotation.T + np.asarray(obj.center)


