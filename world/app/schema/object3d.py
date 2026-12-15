"""Object, optional mesh asset, and rotation scene schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RotationConfig(BaseModel):
    """Yaw/pitch/roll Euler angles in degrees."""
    model_config=ConfigDict(allow_inf_nan=False)

    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0


class AppearanceConfig(BaseModel):
    """Optional debug appearance metadata."""

    color: tuple[int, int, int] | None = None


class ObjectRelationsConfig(BaseModel):
    """Static semantic relationships owned by one object instance.

    ``supported_by`` identifies the object's direct physical support, such as
    another object ID or ``"<space_id>.floor"``. ``contained_in`` identifies
    the enclosing space. ``attached_to`` is reserved for rigid attachments
    such as a wall-mounted object.
    """

    supported_by: str | None = None
    contained_in: str | None = None
    attached_to: tuple[str, ...] = ()


AxisSpec = Literal["x", "-x", "y", "-y", "z", "-z"]


class PhysicsConfig(BaseModel):
    """SI rigid-body properties; objects stay static until explicitly released."""

    shape: Literal['box', 'sphere'] = 'box'
    mass: float = Field(default=1.0, gt=0, le=1000, allow_inf_nan=False)
    restitution: float = Field(default=0.55, ge=0, le=1, allow_inf_nan=False)
    friction: float = Field(default=0.6, ge=0, le=2, allow_inf_nan=False)
    rolling_friction: float = Field(default=0.02, ge=0, le=1, allow_inf_nan=False)


class MeshAssetConfig(BaseModel):
    """A textured mesh aligned deterministically into the object's local OBB.

    ``axis_map`` names the source-mesh axis used for canonical object-local
    ``(+X forward, +Y left, +Z up)``. Pixal3D exports glTF meshes as Y-up, so
    its default mapping is ``local X=-source Z, local Y=-source X,
    local Z=source Y``.
    """

    path: str = Field(min_length=1)
    axis_map: tuple[AxisSpec, AxisSpec, AxisSpec] = ("-z", "-x", "y")
    auto_level: bool = False
    alignment_rotation: RotationConfig = Field(default_factory=RotationConfig)
    fit: Literal["soft", "stretch", "contain"] = "soft"
    bbox_mismatch_weight: float = Field(default=1.0, gt=0.0)
    shape_distortion_weight: float = Field(default=4.0, gt=0.0)
    max_anisotropy: float = Field(default=1.15, ge=1.0)
    max_bbox_overflow: float = Field(default=0.10, ge=0.0)
    anchor: Literal["center", "floor"] = "floor"

    @model_validator(mode="after")
    def validate_axis_map(self) -> "MeshAssetConfig":
        """Require a signed permutation of source X/Y/Z."""
        unsigned = [value.removeprefix("-") for value in self.axis_map]
        if sorted(unsigned) != ["x", "y", "z"]:
            raise ValueError("mesh asset axis_map must use each source axis exactly once")
        return self


class ObjectConfig(BaseModel):
    """Canonical oriented bounding box object."""
    model_config=ConfigDict(allow_inf_nan=False)

    id: str = Field(min_length=1)
    instance_id: str | None = Field(default=None, min_length=1)
    category: str = Field(min_length=1)
    center: tuple[float, float, float]
    extent_local: tuple[float, float, float]
    rotation: RotationConfig = Field(default_factory=RotationConfig)
    appearance: AppearanceConfig | None = None
    mesh_asset: MeshAssetConfig | None = None
    physics: PhysicsConfig | None = None
    relations: ObjectRelationsConfig = Field(default_factory=ObjectRelationsConfig)

    @model_validator(mode='after')
    def validate_physics(self):
        if self.physics and self.physics.shape == 'sphere' and max(self.extent_local)-min(self.extent_local) > 1e-6:
            raise ValueError('sphere extent_local must have three equal diameters')
        return self

    @field_validator("extent_local")
    @classmethod
    def validate_extent(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        """Require all full-size OBB extents to be positive."""
        if any(component <= 0.0 for component in value):
            raise ValueError("all extent_local components must be > 0")
        return value
