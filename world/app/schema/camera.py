"""Camera scene schema."""

from pydantic import BaseModel, Field, model_validator

from app.schema.object3d import RotationConfig


class CameraConfig(BaseModel):
    """Initial camera pose, intrinsics, and canvas sizes."""

    position: tuple[float, float, float]
    orientation: RotationConfig = Field(default_factory=RotationConfig)
    horizontal_fov_deg: float = Field(gt=0.0, lt=180.0)
    display_resolution: tuple[int, int]
    render_resolution: tuple[int, int]
    near: float = Field(gt=0.0)
    far: float

    @model_validator(mode="after")
    def validate_camera(self) -> "CameraConfig":
        """Validate clip planes and central overscan dimensions."""
        if self.far <= self.near:
            raise ValueError("far must be greater than near")
        dw, dh = self.display_resolution
        rw, rh = self.render_resolution
        if min(dw, dh, rw, rh) <= 0:
            raise ValueError("resolution dimensions must be positive")
        if rw < dw or rh < dh:
            raise ValueError("render_resolution must be >= display_resolution")
        return self
