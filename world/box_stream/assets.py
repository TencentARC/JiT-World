from __future__ import annotations

import re
import math

from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field, model_validator

from app.schema.world import WorldConfig

Color = tuple[
    Annotated[int, Field(ge=0, le=255)],
    Annotated[int, Field(ge=0, le=255)],
    Annotated[int, Field(ge=0, le=255)],
]


class Asset(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")
    label: str = Field(min_length=1, max_length=60)
    color: Color

    parts: list[tuple[float, float, float, float, float, float]] = Field(
        min_length=1, max_length=8
    )

    @model_validator(mode="before")
    @classmethod
    def single_bbox(cls, data):
        data = dict(data)
        if "size" in data:
            sx, sy, sz = data.pop("size")
            data["parts"] = [(0, 0, sz / 2, sx, sy, sz)]
        else:
            parts = [
                [*p["center"], *p["size"]] if isinstance(p, dict) else p
                for p in data["parts"]
            ]
            if any(
                len(p) != 6 or not all(math.isfinite(v) for v in p) or min(p[3:]) <= 0
                for p in parts
            ):
                raise ValueError("bbox dimensions must be finite and positive")
            lo = [min(p[d] - p[d + 3] / 2 for p in parts) for d in range(3)]
            hi = [max(p[d] + p[d + 3] / 2 for p in parts) for d in range(3)]

            data["parts"] = [
                tuple((a + b) / 2 for a, b in zip(lo, hi))
                + tuple(b - a for a, b in zip(lo, hi))
            ]
        return data

    @model_validator(mode="after")
    def geometry(self):
        bottom = min(p[2] - p[5] / 2 for p in self.parts)

        self.parts = [(x, y, z - bottom, a, b, c) for x, y, z, a, b, c in self.parts]
        for x, y, z, a, b, c in self.parts:
            if not all(math.isfinite(v) for v in (x, y, z, a, b, c)) or not (
                0 < a <= 12
                and 0 < b <= 12
                and 0 < c <= 20
                and z - c / 2 >= -0.001
                and abs(x) + a / 2 <= 8
                and abs(y) + b / 2 <= 8
                and z + c / 2 <= 24
            ):
                raise ValueError(
                    "asset parts need positive extents, bottom >=0, XY inside +-8m, top <=24m"
                )
        return self


class CompositeAsset(Asset):
    colors: list[Color] | None = None

    @model_validator(mode="before")
    @classmethod
    def single_bbox(cls, data):
        data = dict(data)
        if "size" in data:
            sx, sy, sz = data.pop("size")
            data["parts"] = [[0, 0, sz / 2, sx, sy, sz]]
        else:
            data["parts"] = [
                [*p["center"], *p["size"]] if isinstance(p, dict) else p
                for p in data["parts"]
            ]
        if any(
            len(p) != 6 or not all(math.isfinite(v) for v in p) or min(p[3:]) <= 0
            for p in data["parts"]
        ):
            raise ValueError(
                "parts need six finite coordinates with positive dimensions"
            )
        return data

    @model_validator(mode="after")
    def part_colors(self):
        if self.colors is not None and len(self.colors) != len(self.parts):
            raise ValueError("one color per part")
        return self


def is_tree(category):
    from app.renderer.visible_boxes import box_category

    category = category.partition(" (")[0]
    return box_category(category) == "tree" or category.strip().endswith(
        ("\u6811", "\u677e")
    )


def tree_boxes(world: WorldConfig) -> WorldConfig:
    """Upgrade a whole-tree placeholder to trunk/crown boxes sharing one identity."""
    from app.geometry.transforms import rotation_matrix_yaw_pitch_roll

    objects = []
    for obj in world.objects:
        if (
            obj.instance_id is not None
            or obj.mesh_asset is not None
            or not is_tree(obj.category)
        ):
            objects.append(obj)
            continue
        sx, sy, h = obj.extent_local
        trunk_h, crown_h = 0.60 * h, 0.55 * h
        crown_width = max(sx, sy, 0.65 * h)
        trunk_width = min(sx, sy, 0.10 * h)
        rotation = rotation_matrix_yaw_pitch_roll(
            obj.rotation.yaw, obj.rotation.pitch, obj.rotation.roll
        )

        def part(identity, z, extent, color):
            data = obj.model_dump()
            data.update(
                id=identity,
                instance_id=obj.id,
                center=(
                    np.asarray(obj.center) + np.array([0.0, 0.0, z]) @ rotation.T
                ).tolist(),
                extent_local=extent,
                appearance={"color": color},
            )
            return type(obj).model_validate(data)

        trunk = part(
            obj.id,
            (trunk_h - h) / 2,
            (trunk_width, trunk_width, trunk_h),
            (116, 79, 47),
        )
        crown = part(
            obj.id + ":crown",
            (h - crown_h) / 2,
            (crown_width, crown_width, crown_h),
            obj.appearance.color
            if obj.appearance and obj.appearance.color
            else (61, 125, 54),
        )
        crown.relations = crown.relations.model_copy(
            update={"supported_by": obj.id, "attached_to": (obj.id,)}
        )
        objects.extend((trunk, crown))
    return world.model_copy(update={"objects": objects})


def coarse_world(world: WorldConfig) -> WorldConfig:
    """Collapse legacy generated prop parts; rooms and terrain keep their topology."""
    if any(obj.category == "roof" and "_roof_" in obj.id for obj in world.objects):
        world = world.model_copy(
            update={
                "objects": [
                    obj
                    for obj in world.objects
                    if not (obj.category == "roof" and "_roof_" in obj.id)
                ]
            }
        )
    from app.geometry.obb import obb_world_corners

    groups = {}
    for obj in world.objects:
        if obj.instance_id is not None:
            continue
        match = re.fullmatch(
            r"(live_-?\d+_-?\d+_\d+|open_\d+_group\d+_\d+)_\d+", obj.id
        )
        if match:
            groups.setdefault(match[1], []).append(obj)
    replacements, removed, aliases = {}, set(), {}
    for parts in groups.values():
        if len(parts) < 2:
            continue
        first = min(parts, key=lambda obj: int(obj.id.rsplit("_", 1)[1]))
        corners = np.concatenate([obb_world_corners(obj) for obj in parts])
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        data = first.model_dump()
        data.update(
            center=((lo + hi) / 2).tolist(),
            extent_local=(hi - lo).tolist(),
            rotation={"yaw": 0, "pitch": 0, "roll": 0},
            mesh_asset=None,
        )
        replacements[first.id] = type(first).model_validate(data)
        for part in parts:
            aliases[part.id] = first.id
            if part.id != first.id:
                removed.add(part.id)
    if not replacements:
        return tree_boxes(world)
    objects = [
        replacements.get(obj.id, obj).model_copy(deep=True)
        for obj in world.objects
        if obj.id not in removed
    ]
    for obj in objects:
        for field, value in obj.relations.model_dump().items():
            if isinstance(value, str) and value in aliases:
                setattr(obj.relations, field, aliases[value])
            elif isinstance(value, tuple):
                setattr(
                    obj.relations,
                    field,
                    tuple(dict.fromkeys(aliases.get(item, item) for item in value)),
                )
    return tree_boxes(world.model_copy(update={"objects": objects}))
