"""Canonical world and room schemas."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schema.camera import CameraConfig
from app.schema.object3d import ObjectConfig


class CoordinateSystemConfig(BaseModel):
    """Explicit canonical coordinate-system declaration."""

    handedness: str
    up_axis: str
    unit: str

    @model_validator(mode="after")
    def validate_convention(self) -> "CoordinateSystemConfig":
        """Accept only the fixed Milestone 0 convention."""
        if (self.handedness, self.up_axis, self.unit) != ("right", "z", "meter"):
            raise ValueError("coordinate_system must be right-handed, z-up, and meter")
        return self


class OpeningConfig(BaseModel):
    """Door or window rectangle hosted by a polygon wall."""

    id: str = Field(min_length=1)
    host_wall_index: int = Field(ge=0)
    offset_along_wall: float = Field(ge=0.0)
    width: float = Field(gt=0.0)
    bottom_z: float
    top_z: float

    @model_validator(mode="after")
    def validate_height(self) -> "OpeningConfig":
        """Require a positive opening height."""
        if self.top_z <= self.bottom_z:
            raise ValueError("opening top_z must be greater than bottom_z")
        return self


class SpaceConfig(BaseModel):
    """Polygonal room with walls derived from consecutive edges."""

    id: str = Field(min_length=1)
    kind: Literal["indoor", "outdoor", "transition"] = "indoor"
    floor_polygon: list[tuple[float, float]]
    floor_z: float
    floor_z_vertices: list[float] | None = None
    floor_color: tuple[int, int, int] | None = None
    wall_color: tuple[int, int, int] | None = None
    ceiling_color: tuple[int, int, int] | None = None
    ceiling_z: float
    openings: list[OpeningConfig] = Field(default_factory=list)

    @field_validator('floor_color','wall_color','ceiling_color')
    @classmethod
    def validate_color(cls,value):
        if value is not None and any(v<0 or v>255 for v in value):raise ValueError('RGB components must be in 0..255')
        return value

    @field_validator("floor_polygon")
    @classmethod
    def validate_polygon(cls, value: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Require at least three polygon vertices."""
        if len(value) < 3:
            raise ValueError("floor_polygon must contain at least 3 points")
        return value

    @model_validator(mode="after")
    def validate_space(self) -> "SpaceConfig":
        """Validate room height and opening wall references."""
        if self.floor_z_vertices is not None and len(self.floor_z_vertices) != len(self.floor_polygon):
            raise ValueError("floor_z_vertices must match floor_polygon length")
        floor_max = max(self.floor_z_vertices or [self.floor_z])
        if self.ceiling_z <= floor_max:
            raise ValueError("ceiling_z must be above every floor vertex")
        for opening in self.openings:
            if opening.host_wall_index >= len(self.floor_polygon):
                raise ValueError(f"opening {opening.id} host_wall_index is out of range")
            wall_start = self.floor_polygon[opening.host_wall_index]
            wall_end = self.floor_polygon[(opening.host_wall_index + 1) % len(self.floor_polygon)]
            wall_length = ((wall_end[0] - wall_start[0]) ** 2 + (wall_end[1] - wall_start[1]) ** 2) ** 0.5
            if opening.offset_along_wall + opening.width > wall_length + 1e-9:
                raise ValueError(f"opening {opening.id} exceeds its host wall")
            if opening.bottom_z < self.floor_z or opening.top_z > self.ceiling_z:
                raise ValueError(f"opening {opening.id} exceeds room vertical bounds")
        return self


class StreamingConfig(BaseModel):
    """Background world-generation policy attached to a seed scene."""

    enabled: bool = True
    chunk_size_m: float = Field(default=16.0, gt=1.0)
    preload_radius: int = Field(default=1, ge=0, le=4)
    lookahead_chunks: int = Field(default=1, ge=0, le=4)
    workers: int = Field(default=1, ge=1, le=4)
    batch_size: int = Field(default=1, ge=1, le=8)
    generation_seed: int = 42
    region_size_chunks: int = Field(default=4, ge=2, le=8)
    max_lookahead_chunks: int = Field(default=8, ge=1, le=32)
    retain_radius: int = Field(default=10, ge=1)
    cache_dir: str = "outputs/stream_cache"
    generator_command: tuple[str, ...] | None = None
    world_prompt: str = (
        "A coherent mixed indoor and outdoor world with connected rooms, vertical "
        "circulation, landmarks, and physically plausible object support relations."
    )


class WorldConfig(BaseModel):
    """Complete canonical static world definition."""

    id: str = Field(min_length=1)
    coordinate_system: CoordinateSystemConfig
    spaces: list[SpaceConfig]
    objects: list[ObjectConfig]
    camera_start: CameraConfig
    streaming: StreamingConfig | None = None
    sky_color: tuple[int, int, int] | None = None

    @field_validator('sky_color')
    @classmethod
    def validate_sky_color(cls, value):
        if value is not None and any(v < 0 or v > 255 for v in value):
            raise ValueError('Sky RGB components must be in 0..255')
        return value

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "WorldConfig":
        """Require unique IDs and valid, acyclic static scene relationships."""
        for label, values in (("space", self.spaces), ("object", self.objects)):
            ids = [value.id for value in values]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {label} id")
        space_ids = {space.id for space in self.spaces}
        object_ids = {obj.id for obj in self.objects}
        opening_ids = {
            opening.id
            for space in self.spaces
            for opening in space.openings
        }
        support_parent: dict[str, str] = {}
        for obj in self.objects:
            relations = obj.relations
            if relations.contained_in is not None and relations.contained_in not in space_ids:
                raise ValueError(
                    f"object {obj.id} contained_in references unknown space "
                    f"{relations.contained_in}"
                )
            if relations.supported_by is not None:
                parent = relations.supported_by
                valid_floor = (
                    parent.endswith(".floor")
                    and parent.removesuffix(".floor") in space_ids
                )
                if parent not in object_ids and not valid_floor:
                    raise ValueError(
                        f"object {obj.id} supported_by references unknown object "
                        f"or floor {parent}"
                    )
                if parent == obj.id:
                    raise ValueError(f"object {obj.id} cannot support itself")
                support_parent[obj.id] = parent
            for target in relations.attached_to:
                valid_wall = False
                if ".wall." in target:
                    space_id, _, wall_text = target.rpartition(".wall.")
                    valid_wall = (
                        space_id in space_ids
                        and wall_text.isdigit()
                        and int(wall_text) < len(
                            next(space for space in self.spaces if space.id == space_id).floor_polygon
                        )
                    )
                if (
                    target not in object_ids
                    and target not in opening_ids
                    and target not in space_ids
                    and not valid_wall
                ):
                    raise ValueError(
                        f"object {obj.id} attached_to references unknown entity {target}"
                    )
                if target == obj.id:
                    raise ValueError(f"object {obj.id} cannot attach to itself")

        for start in support_parent:
            seen = {start}
            current = start
            while current in support_parent:
                current = support_parent[current]
                if current in seen:
                    raise ValueError(f"support relation cycle involving {start}")
                seen.add(current)
        return self
