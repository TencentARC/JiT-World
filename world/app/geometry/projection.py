"""Perspective projection with fixed-focal-length render overscan."""

from dataclasses import dataclass
import math


from app.runtime.world_runtime import CameraState


@dataclass(frozen=True)
class Intrinsics:
    """Square-pixel camera intrinsics on a selected canvas."""

    fx: float
    fy: float
    cx: float
    cy: float


def render_intrinsics(camera: CameraState) -> Intrinsics:
    """Compute render intrinsics while preserving display focal length."""
    display_width, _ = camera.display_resolution
    render_width, render_height = camera.render_resolution
    fx = display_width / (2.0 * math.tan(math.radians(camera.horizontal_fov_deg) / 2.0))
    return Intrinsics(fx=fx, fy=fx, cx=render_width / 2.0, cy=render_height / 2.0)


