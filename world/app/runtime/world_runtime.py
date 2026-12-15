"""Immutable-ish runtime representations independent of pygame."""

from dataclasses import dataclass, field, replace

import numpy as np

from app.schema.world import WorldConfig
from app.utils.math_utils import FloatArray


@dataclass
class CameraState:
    """Current camera pose and fixed projection parameters."""

    position: FloatArray
    yaw: float
    pitch: float
    roll: float
    horizontal_fov_deg: float
    display_resolution: tuple[int, int]
    render_resolution: tuple[int, int]
    near: float
    far: float

    def copy(self) -> "CameraState":
        """Return a detached camera state for deterministic frame snapshots."""
        return replace(self, position=self.position.copy())


@dataclass(frozen=True)
class WorldRuntime:
    """Validated canonical world used directly by the compiler."""

    config: WorldConfig
    exploration_context: dict = field(default_factory=dict, compare=False)
    npc_targets: list = field(default_factory=list, compare=False)

    @classmethod
    def from_config(cls, config: WorldConfig) -> "WorldRuntime":
        """Construct runtime data from a validated schema."""
        return cls(config=config)

    def initial_camera(self) -> CameraState:
        """Create a mutable camera state from the scene's initial pose."""
        source = self.config.camera_start
        return CameraState(
            position=np.asarray(source.position, dtype=np.float64),
            yaw=source.orientation.yaw,
            pitch=source.orientation.pitch,
            roll=source.orientation.roll,
            horizontal_fov_deg=source.horizontal_fov_deg,
            display_resolution=source.display_resolution,
            render_resolution=source.render_resolution,
            near=source.near,
            far=source.far,
        )

