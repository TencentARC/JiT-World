from __future__ import annotations

from copy import deepcopy
import json
import math
import re
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from app.geometry.room import floor_height_at
from app.schema.world import WorldConfig
from .geometry import rectangles_overlap, vegetation_boxes

MAX_STEP_HEIGHT = 0.35


class LayoutOpening(BaseModel):
    id: str
    host_wall_index: int = Field(ge=0)
    offset_along_wall: float = Field(ge=0)
    width: float = Field(gt=0)
    bottom_z: float
    top_z: float


class LayoutSpace(BaseModel):
    id: str
    kind: Literal["indoor", "outdoor", "transition"]
    floor_polygon: list[tuple[float, float]]
    floor_z: float
    floor_z_vertices: list[float] | None = None
    ceiling_z: float
    floor_color: tuple[int, int, int] | None = None
    wall_color: tuple[int, int, int] | None = None
    ceiling_color: tuple[int, int, int] | None = None
    openings: list[LayoutOpening] = Field(default_factory=list)

    @field_validator("floor_polygon")
    @classmethod
    def polygon_has_area(
        cls, value: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        if len(value) < 3:
            raise ValueError("floor polygon needs at least three vertices")
        return value


class LayoutObject(BaseModel):
    id: str
    category: str
    center: tuple[float, float, float]
    extent_local: tuple[float, float, float]
    supported_by: str
    contained_in: str
    yaw: float = 0.0
    color: tuple[int, int, int] | None = None
    fixed: bool = False
    mass: float | None = Field(default=None, gt=0, le=1000)

    @field_validator("extent_local")
    @classmethod
    def positive_extent(
        cls, value: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        if any(component <= 0 for component in value):
            raise ValueError("object extents must be positive")
        return value


class GeneratedLayout(BaseModel):
    summary: str
    spaces: list[LayoutSpace]
    objects: list[LayoutObject]
    placement_adjustments: list[dict[str, Any]] = Field(default_factory=list)


WorldSide = Literal["north", "east", "south", "west"]


class PlannedExit(BaseModel):
    side: WorldSide
    offset: float = Field(ge=0.2, le=0.8)


class PlannedArea(BaseModel):
    kind: Literal["road", "footpath", "river", "plaza", "garden", "field", "yard"]
    shape: Literal["straight", "left_turn", "right_turn", "fork", "crossing", "patch"]
    exits: list[PlannedExit] = Field(min_length=1, max_length=4)
    width: float = Field(ge=1.0, le=6.0)

    @model_validator(mode="after")
    def exits_are_unique(self) -> "PlannedArea":
        sides = [exit.side for exit in self.exits]
        if len(sides) != len(set(sides)):
            raise ValueError("area exit sides must be unique")
        return self


class PlannedFurnishing(BaseModel):
    """Model-chosen geometry in the building's declared furnishing coordinate frame."""

    id: str = Field(min_length=1, max_length=60)
    category: str = Field(min_length=1, max_length=80)
    center: tuple[float, float, float] = Field(
        description="XY follows building.furnishing_coordinates; Z is center height above this floor"
    )
    extent: tuple[float, float, float]
    yaw: float = 0.0
    color: tuple[int, int, int] | None = None
    supported_by: str = "floor"
    fixed: bool = False
    mass: float | None = Field(default=None, gt=0, le=1000)

    @field_validator("extent")
    @classmethod
    def positive_dimensions(
        cls, value: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        if any(component <= 0 for component in value):
            raise ValueError("furnishing extent components must be positive meters")
        return value


class PlannedWindow(BaseModel):
    side: WorldSide
    offset: float = Field(default=0.5, ge=0, le=1)
    width: float = Field(default=1.2, ge=0.3, le=3.6)
    sill_height: float = Field(default=1.0, ge=0.5, le=1.8)
    height: float = Field(default=1.1, ge=0.3, le=1.8)


class PlannedRoomConnection(BaseModel):
    first: int = Field(ge=0)
    second: int = Field(ge=0)
    kind: Literal["open", "door"] = "door"
    offset: float = Field(default=0.5, ge=0, le=1)
    width: float = Field(default=0.95, ge=0.8, le=3.5)


class PlannedBuildingBlock(BaseModel):
    room_type: str = Field(min_length=1, max_length=40)
    bounds_xy: tuple[float, float, float, float]
    furnishings: list[str | PlannedFurnishing] = Field(
        default_factory=list, max_length=48
    )
    private: bool = False
    windows: list[PlannedWindow] = Field(default_factory=list, max_length=6)
    floor_color: tuple[int, int, int] | None = None
    wall_color: tuple[int, int, int] | None = None
    ceiling_color: tuple[int, int, int] | None = None
    ceiling_height: float | None = Field(default=None, ge=2.6, le=4.5)
    upper_room_type: str | None = Field(default=None, min_length=1, max_length=40)
    upper_furnishings: list[str | PlannedFurnishing] | None = Field(
        default=None, max_length=48
    )


class PlannedBuilding(BaseModel):
    room_type: str = Field(min_length=1, max_length=40)
    position: Literal["northwest", "northeast", "southwest", "southeast"]
    size: tuple[
        Annotated[float, Field(ge=3.0, le=12.0)],
        Annotated[float, Field(ge=3.0, le=12.0)],
    ]
    height: float = Field(ge=2.6, le=4.5)
    door_side: WorldSide
    furnishings: list[str | PlannedFurnishing] = Field(
        default_factory=list, max_length=48
    )
    blocks: list[PlannedBuildingBlock] = Field(default_factory=list, max_length=10)
    connections: Literal["open", "doors"] = "open"
    room_connections: list[PlannedRoomConnection] | None = Field(
        default=None, max_length=20
    )
    entrance_block: int | None = Field(default=None, ge=0)
    entrance_offset: float = Field(default=0.5, ge=0, le=1)
    furnishing_coordinates: Literal["room", "building"] = "room"

    @field_validator("size")
    @classmethod
    def building_size_is_reasonable(
        cls, value: tuple[float, float]
    ) -> tuple[float, float]:
        if not all(3.0 <= component <= 12.0 for component in value):
            raise ValueError("building size components must be in [3.0, 12.0] m")
        return value

    @model_validator(mode="after")
    def blocks_form_connected_footprint(self) -> "PlannedBuilding":
        if not self.blocks:
            return self
        width, depth = self.size
        adjacency = {i: set() for i in range(len(self.blocks))}
        for i, block in enumerate(self.blocks):
            if block.ceiling_height is not None and block.ceiling_height > self.height:
                raise ValueError("room ceiling_height must not exceed building.height")
            a, b, c, d = block.bounds_xy
            if not (
                0 <= a < c <= width
                and 0 <= b < d <= depth
                and c - a >= 1.6
                and d - b >= 1.6
            ):
                raise ValueError(
                    "block bounds must fit building.size in local meters; each side must be at least 1.6 m"
                )
            for j, other in enumerate(self.blocks[:i]):
                e, f, g, h = other.bounds_xy
                overlap_x, overlap_y = min(c, g) - max(a, e), min(d, h) - max(b, f)
                if overlap_x > 1e-6 and overlap_y > 1e-6:
                    raise ValueError(
                        "building blocks must not overlap; join them along a shared edge"
                    )
                vertical = (
                    abs(a - g) <= 1e-6 or abs(c - e) <= 1e-6
                ) and overlap_y >= 1.2
                horizontal = (
                    abs(b - h) <= 1e-6 or abs(d - f) <= 1e-6
                ) and overlap_x >= 1.2
                if vertical or horizontal:
                    adjacency[i].add(j)
                    adjacency[j].add(i)
        if self.room_connections is not None:
            explicit = {i: set() for i in adjacency}
            for connection in self.room_connections:
                first, second = connection.first, connection.second
                if first not in adjacency or second not in adjacency[first]:
                    raise ValueError(
                        "room_connections must reference two blocks sharing at least 1.2 m of wall"
                    )
                explicit[first].add(second)
                explicit[second].add(first)
            adjacency = explicit
        reached, pending = set(), [0]
        while pending:
            index = pending.pop()
            if index not in reached:
                reached.add(index)
                pending.extend(adjacency[index] - reached)
        if len(reached) != len(self.blocks):
            raise ValueError(
                "all building blocks must connect through shared edges at least 1.2 m wide"
            )
        if self.room_connections is not None and self.entrance_block is not None:
            entrance = self.entrance_block
            if entrance not in adjacency:
                raise ValueError("entrance_block must reference an existing room")
            public_rooms = {
                i for i, block in enumerate(self.blocks) if not block.private
            }
            for index, block in enumerate(self.blocks):
                if not block.private:
                    continue
                reached, pending = set(), [entrance] if entrance != index else []
                while pending:
                    current = pending.pop()
                    if current in reached or current == index:
                        continue
                    reached.add(current)
                    pending.extend(adjacency[current] - reached - {index})
                if not public_rooms <= reached:
                    raise ValueError(
                        f"private block {index} is the only route from the entrance to public blocks "
                        f"{sorted(public_rooms - reached)}; connect public rooms without crossing private rooms"
                    )
        extent = (
            min(b.bounds_xy[0] for b in self.blocks),
            min(b.bounds_xy[1] for b in self.blocks),
            max(b.bounds_xy[2] for b in self.blocks),
            max(b.bounds_xy[3] for b in self.blocks),
        )
        if any(abs(a - b) > 1e-6 for a, b in zip(extent, (0, 0, width, depth))):
            raise ValueError(
                "the union of block bounds must span building.size, starting at local (0,0)"
            )
        return self


class PlannedLandmark(BaseModel):
    category: str = Field(min_length=1, max_length=40)
    position: Literal["northwest", "northeast", "southwest", "southeast", "center"]
    center_xy: tuple[float, float] | None = None
    extent: tuple[
        Annotated[float, Field(ge=0.3, le=5.0)],
        Annotated[float, Field(ge=0.3, le=5.0)],
        Annotated[float, Field(ge=0.3, le=5.0)],
    ]

    @field_validator("extent")
    @classmethod
    def landmark_extent_is_reasonable(
        cls,
        value: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        if not all(0.3 <= component <= 5.0 for component in value):
            raise ValueError("landmark extent components must be in [0.3, 5.0] m")
        return value


class ChunkPlan(BaseModel):
    scene_type: str = Field(min_length=1, max_length=60)
    terrain_theme: Literal["meadow", "forest", "rocky", "plaza", "desert"]
    elevation_delta: float = Field(ge=-1.5, le=1.5)
    areas: list[PlannedArea] = Field(max_length=3)
    building: PlannedBuilding | None
    landmarks: list[PlannedLandmark] = Field(max_length=4)


def _neighbor_boundary_facts(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose only neighbor edges that actually touch this chunk."""
    x0, y0, x1, y1 = request["bounds_xy"]
    facts: list[dict[str, Any]] = []
    for neighbor in request.get("neighbor_context", []):
        for space in neighbor.get("spaces", []):
            polygon = space["floor_polygon"]
            for wall_index, start in enumerate(polygon):
                end = polygon[(wall_index + 1) % len(polygon)]
                vertical = abs(start[0] - end[0]) <= 1e-7
                horizontal = abs(start[1] - end[1]) <= 1e-7
                touches = (
                    vertical
                    and (abs(start[0] - x0) <= 1e-7 or abs(start[0] - x1) <= 1e-7)
                    and min(max(start[1], end[1]), y1) - max(min(start[1], end[1]), y0)
                    > 1e-7
                ) or (
                    horizontal
                    and (abs(start[1] - y0) <= 1e-7 or abs(start[1] - y1) <= 1e-7)
                    and min(max(start[0], end[0]), x1) - max(min(start[0], end[0]), x0)
                    > 1e-7
                )
                if not touches:
                    continue
                edge = np.asarray(end, dtype=np.float64) - np.asarray(
                    start, dtype=np.float64
                )
                direction = edge / np.linalg.norm(edge)
                openings = []
                for opening in space.get("openings", []):
                    if opening["host_wall_index"] != wall_index:
                        continue
                    first = (
                        np.asarray(start, dtype=np.float64)
                        + direction * opening["offset_along_wall"]
                    )
                    second = first + direction * opening["width"]
                    openings.append(
                        {
                            "world_segment": [first.tolist(), second.tolist()],
                            "bottom_z": opening["bottom_z"],
                            "top_z": opening["top_z"],
                        }
                    )
                facts.append(
                    {
                        "space_id": space["id"],
                        "kind": space["kind"],
                        "shared_edge": [start, end],
                        "floor_z": space["floor_z"],
                        "floor_z_vertices": space.get("floor_z_vertices"),
                        "ceiling_z": space["ceiling_z"],
                        "openings": openings,
                    }
                )
    return facts


def _neighbor_area_contacts(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Return immutable linear-feature intervals on this chunk boundary."""
    x0, y0, x1, y1 = request["bounds_xy"]
    contacts: list[dict[str, Any]] = []

    def add(
        kind: str, side: WorldSide, low: float, high: float, floor_z: float
    ) -> None:
        axis_low, axis_high = (x0, x1) if side in {"north", "south"} else (y0, y1)
        low, high = max(axis_low, min(low, high)), min(axis_high, max(low, high))
        if high - low <= 1e-7:
            return
        contact = {
            "kind": kind,
            "side": side,
            "low": round(min(low, high), 6),
            "high": round(max(low, high), 6),
            "floor_z": round(floor_z, 6),
        }
        if contact not in contacts:
            contacts.append(contact)

    for fact in _neighbor_boundary_facts(request):
        if fact["kind"] != "outdoor" or not any(
            token in fact["space_id"].lower() for token in ("road", "path", "trail")
        ):
            continue
        start, end = fact["shared_edge"]
        if abs(start[1] - y1) <= 1e-7 and abs(end[1] - y1) <= 1e-7:
            add("road", "north", start[0], end[0], fact["floor_z"])
        elif abs(start[1] - y0) <= 1e-7 and abs(end[1] - y0) <= 1e-7:
            add("road", "south", start[0], end[0], fact["floor_z"])
        elif abs(start[0] - x1) <= 1e-7 and abs(end[0] - x1) <= 1e-7:
            add("road", "east", start[1], end[1], fact["floor_z"])
        elif abs(start[0] - x0) <= 1e-7 and abs(end[0] - x0) <= 1e-7:
            add("road", "west", start[1], end[1], fact["floor_z"])

    for neighbor in request.get("neighbor_context", []):
        for obj in neighbor.get("objects", []):
            category = str(obj.get("category", ""))
            if not category.endswith("_surface"):
                continue
            kind = category.removesuffix("_surface")
            if kind not in {"road", "footpath", "river"}:
                continue
            cx, cy, cz = obj["center"]
            ex, ey, ez = obj["extent_local"]
            minimum_x, maximum_x = cx - ex / 2.0, cx + ex / 2.0
            minimum_y, maximum_y = cy - ey / 2.0, cy + ey / 2.0
            floor_z = cz - ez / 2.0
            if abs(maximum_y - y0) <= 1e-6:
                add(kind, "south", minimum_x, maximum_x, floor_z)
            if abs(minimum_y - y1) <= 1e-6:
                add(kind, "north", minimum_x, maximum_x, floor_z)
            if abs(maximum_x - x0) <= 1e-6:
                add(kind, "west", minimum_y, maximum_y, floor_z)
            if abs(minimum_x - x1) <= 1e-6:
                add(kind, "east", minimum_y, maximum_y, floor_z)
    return contacts


def _uncovered_rectangles(rect, surfaces):
    remaining = [rect]
    for a, b, c, d in surfaces:
        pieces = []
        for x0, y0, x1, y1 in remaining:
            lx, ly, hx, hy = max(a, x0), max(b, y0), min(c, x1), min(d, y1)
            if hx <= lx or hy <= ly:
                pieces.append([x0, y0, x1, y1])
            else:
                pieces.extend(
                    [
                        p
                        for p in (
                            [x0, y0, lx, y1],
                            [hx, y0, x1, y1],
                            [lx, y0, hx, ly],
                            [lx, hy, hx, y1],
                        )
                        if p[2] - p[0] > 1e-6 and p[3] - p[1] > 1e-6
                    ]
                )
        remaining = pieces
    return remaining


def _nearest_clear_center(
    target: tuple[float, float],
    extent: tuple[float, float],
    bounds: list[tuple[float, float, float, float]],
    obstacles: list[tuple[float, float, float, float]],
) -> tuple[float, float]:
    """Fit one model-chosen box near its desired position using obstacle edges."""
    half_x, half_y = extent[0] / 2, extent[1] / 2
    candidates = []
    for a, b, c, d in bounds:
        lo_x, hi_x, lo_y, hi_y = a + half_x, c - half_x, b + half_y, d - half_y
        if lo_x > hi_x or lo_y > hi_y:
            continue
        xs = {min(hi_x, max(lo_x, target[0])), lo_x, hi_x}
        ys = {min(hi_y, max(lo_y, target[1])), lo_y, hi_y}
        for left, bottom, right, top in obstacles:
            xs.update((left - half_x, right + half_x))
            ys.update((bottom - half_y, top + half_y))
        for x in xs:
            for y in ys:
                if not (lo_x <= x <= hi_x and lo_y <= y <= hi_y):
                    continue
                if any(
                    min(x + half_x, right) > max(x - half_x, left) + 1e-6
                    and min(y + half_y, top) > max(y - half_y, bottom) + 1e-6
                    for left, bottom, right, top in obstacles
                ):
                    continue
                candidates.append(((x - target[0]) ** 2 + (y - target[1]) ** 2, x, y))
    if not candidates:
        raise ValueError(
            "no free footprint for this box; reduce its size or object count"
        )
    _, x, y = min(candidates)
    return x, y


def _is_linear_landmark(category: str) -> bool:
    return category.lower().split("_")[-1] in {
        "river",
        "stream",
        "creek",
        "road",
        "footpath",
        "trail",
    }


def _building_rooms(
    building: PlannedBuilding,
    bounds: tuple[float, float, float, float],
    prefix: str,
    floor_z: float,
) -> list[LayoutSpace]:
    """Compile connected rectangular blocks with paired openings on shared walls."""
    x0, y0, x1, y1 = bounds
    blocks = building.blocks or [
        PlannedBuildingBlock(
            room_type=building.room_type, bounds_xy=(0, 0, x1 - x0, y1 - y0)
        )
    ]
    rooms = []
    for index, block in enumerate(blocks):
        a, b, c, d = block.bounds_xy
        name = re.sub(r"[^a-z0-9]+", "_", block.room_type.lower()).strip("_") or "room"
        suffix = f"_block_{index}" if building.blocks else ""
        rooms.append(
            LayoutSpace(
                id=f"{prefix}_{name}_room{suffix}",
                kind="indoor",
                floor_polygon=[
                    (x0 + a, y0 + b),
                    (x0 + c, y0 + b),
                    (x0 + c, y0 + d),
                    (x0 + a, y0 + d),
                ],
                floor_z=floor_z,
                ceiling_z=floor_z + (block.ceiling_height or building.height),
                floor_color=block.floor_color,
                wall_color=block.wall_color,
                ceiling_color=block.ceiling_color,
            )
        )

    wall_index = {"south": 0, "east": 1, "north": 2, "west": 3}[building.door_side]
    axis = 1 if wall_index in (0, 2) else 0
    boundary = {"south": y0, "east": x1, "north": y1, "west": x0}[building.door_side]
    candidates = []
    for index, room in enumerate(rooms):
        a, b = room.floor_polygon[wall_index], room.floor_polygon[(wall_index + 1) % 4]
        if building.entrance_block is None:
            exterior = abs(a[axis] - boundary) < 1e-6 and abs(b[axis] - boundary) < 1e-6
        else:
            exterior = index == building.entrance_block and not any(
                overlap is not None and overlap[0] == wall_index
                for other in rooms
                if other is not room
                for overlap in [_shared_edge_overlap(room, other)]
            )
        if exterior:
            candidates.append((float(np.linalg.norm(np.asarray(b) - a)), room))
    if not candidates:
        raise ValueError("entrance_block door_side must be an exposed exterior wall")
    length, entrance = max(candidates, key=lambda item: item[0])
    width = min(1.5, length - 0.6)
    entrance.openings.append(
        LayoutOpening(
            id=f"{prefix}_building_door",
            host_wall_index=wall_index,
            offset_along_wall=min(
                length - width - 0.15,
                max(0.15, length * building.entrance_offset - width / 2),
            ),
            width=width,
            bottom_z=floor_z,
            top_z=floor_z + min(2.2, building.height),
        )
    )

    explicit = (
        None
        if building.room_connections is None
        else {
            frozenset((connection.first, connection.second)): connection
            for connection in building.room_connections
        }
    )

    def private(block: PlannedBuildingBlock) -> bool:
        return block.private or bool(
            re.search(r"bedroom|bathroom|toilet|washroom", block.room_type, re.I)
        )

    for index, first in enumerate(rooms):
        for second_index, second in enumerate(rooms[index + 1 :], index + 1):
            connection = (
                None
                if explicit is None
                else explicit.get(frozenset((index, second_index)))
            )
            if explicit is not None and connection is None:
                continue
            overlap = _shared_edge_overlap(first, second)
            if overlap is None:
                continue
            first_wall, second_wall, start, end = overlap
            start, end = np.asarray(start), np.asarray(end)
            length = float(np.linalg.norm(end - start))
            if length < 1.2 - 1e-6:
                continue
            is_open = (
                (connection.kind == "open")
                if connection
                else building.connections == "open"
            )
            is_open = is_open and not (
                private(blocks[index]) or private(blocks[second_index])
            )
            width = (
                length
                if is_open
                else min(connection.width if connection else 1.0, length - 0.2)
            )
            direction = (end - start) / length
            offset = min(
                length - width,
                max(
                    0.0, length * (connection.offset if connection else 0.5) - width / 2
                ),
            )
            endpoints = (
                start + direction * offset,
                start + direction * (offset + width),
            )
            for room, wall in ((first, first_wall), (second, second_wall)):
                origin = np.asarray(room.floor_polygon[wall])
                wall_direction = np.asarray(room.floor_polygon[(wall + 1) % 4]) - origin
                wall_direction /= np.linalg.norm(wall_direction)
                offset = min(
                    float(np.dot(point - origin, wall_direction)) for point in endpoints
                )
                room.openings.append(
                    LayoutOpening(
                        id=f"{room.id}_join_{len(room.openings)}",
                        host_wall_index=wall,
                        offset_along_wall=max(0.0, offset),
                        width=width,
                        bottom_z=floor_z,
                        top_z=min(first.ceiling_z, second.ceiling_z)
                        if is_open
                        else floor_z + 2.2,
                    )
                )

    for index, (room, block) in enumerate(zip(rooms, blocks)):
        for number, window in enumerate(block.windows):
            wall = {"south": 0, "east": 1, "north": 2, "west": 3}[window.side]
            start, end = (
                np.asarray(room.floor_polygon[wall]),
                np.asarray(room.floor_polygon[(wall + 1) % 4]),
            )
            length = float(np.linalg.norm(end - start))
            width = min(window.width, length - 0.3)
            offset = min(
                length - width - 0.15, max(0.15, length * window.offset - width / 2)
            )
            direction = (end - start) / length
            segment = (
                tuple(start + offset * direction),
                tuple(start + (offset + width) * direction),
            )
            for other in rooms:
                if other is room:
                    continue
                overlap = _shared_edge_overlap(room, other)
                if (
                    overlap
                    and overlap[0] == wall
                    and _segments_share_positive_length(
                        *segment, overlap[2], overlap[3]
                    )
                ):
                    raise ValueError(
                        f"window in block {index} must face outdoors rather than another room"
                    )
            bottom = floor_z + window.sill_height
            top = min(bottom + window.height, room.ceiling_z - 0.15)
            if any(
                opening.host_wall_index == wall
                and offset < opening.offset_along_wall + opening.width
                and offset + width > opening.offset_along_wall
                and bottom < opening.top_z
                and top > opening.bottom_z
                for opening in room.openings
            ):
                raise ValueError(
                    f"window in block {index} overlaps a door; choose another position"
                )
            room.openings.append(
                LayoutOpening(
                    id=f"{room.id}_window_{number}",
                    host_wall_index=wall,
                    offset_along_wall=offset,
                    width=width,
                    bottom_z=bottom,
                    top_z=top,
                )
            )
    return rooms


def _compile_room_furnishings(
    room: LayoutSpace,
    furnishings: list[str | PlannedFurnishing],
    prefix: str,
    objects: list[LayoutObject],
    adjustments: list[dict[str, Any]],
    coordinate_origin: tuple[float, float] = (0, 0),
) -> None:
    xs, ys = zip(*room.floor_polygon)
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    items = []
    for index, furnishing in enumerate(furnishings):
        if isinstance(furnishing, str):
            furnishing = PlannedFurnishing(
                id=f"furnishing_{index}",
                category=furnishing,
                center=(
                    (index + 1) * (x1 - x0) / (len(furnishings) + 1),
                    (y1 - y0) / 2,
                    0.45,
                ),
                extent=(min(1.2, (x1 - x0) / 3), 0.7, 0.9),
            )
        elif coordinate_origin != (0, 0):
            furnishing = furnishing.model_copy(
                update={
                    "center": (
                        furnishing.center[0] - coordinate_origin[0],
                        furnishing.center[1] - coordinate_origin[1],
                        furnishing.center[2],
                    )
                }
            )
        items.append(furnishing)
    by_id = {item.id: item for item in items}
    if len(by_id) != len(items):
        raise ValueError(f"furnishing ids must be unique inside {room.id}")
    compiled: dict[str, LayoutObject] = {}
    active: set[str] = set()
    shifts: dict[str, tuple[float, float]] = {}
    portals = []
    for opening in room.openings:
        if opening.bottom_z > room.floor_z + 0.25 or opening.top_z < room.floor_z + 1.7:
            continue
        a, b = _opening_world_segment(room, opening)
        a, b = np.asarray(a), np.asarray(b)
        along = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-along[1], along[0]])
        approach = np.asarray(
            [
                point + side * normal * 0.75
                for point in (a - along * 0.03, b + along * 0.03)
                for side in (-1, 1)
            ]
        )
        portals.append(
            (
                float(approach[:, 0].min()),
                float(approach[:, 1].min()),
                float(approach[:, 0].max()),
                float(approach[:, 1].max()),
            )
        )

    def compile_item(item: PlannedFurnishing) -> LayoutObject:
        if item.id in compiled:
            return compiled[item.id]
        if item.id in active:
            raise ValueError(f"cyclic furnishing support in {room.id}: {item.id}")
        active.add(item.id)
        support = None
        if item.supported_by != "floor":
            if item.supported_by not in by_id:
                raise ValueError(
                    f"furnishing {item.id} references missing local support {item.supported_by}"
                )
            support = compile_item(by_id[item.supported_by])
        cx, cy, cz = (
            x0 + item.center[0],
            y0 + item.center[1],
            room.floor_z + item.center[2],
        )
        if support is not None:
            dx, dy = shifts[item.supported_by]
            cx, cy = cx + dx, cy + dy
        if not item.fixed:
            cz = (
                (support.center[2] + support.extent_local[2] / 2)
                if support
                else room.floor_z
            ) + item.extent[2] / 2
        obj = LayoutObject(
            id=f"{prefix}{item.id}",
            category=item.category,
            center=(cx, cy, cz),
            extent_local=item.extent,
            supported_by=support.id if support else f"{room.id}.floor",
            contained_in=room.id,
            yaw=item.yaw,
            color=item.color,
            fixed=item.fixed,
            mass=item.mass,
        )
        corners = _layout_object_corners(obj)
        half_x, half_y = np.ptp(corners[:, 0]) / 2, np.ptp(corners[:, 1]) / 2
        overflow = max(
            x0 - corners[:, 0].min(),
            corners[:, 0].max() - x1,
            y0 - corners[:, 1].min(),
            corners[:, 1].max() - y1,
        )
        if overflow > 0.15 + 1e-6:
            raise ValueError(
                f"furnishing {item.id} center {item.center[:2]} and extent {item.extent[:2]} "
                f"exceed its room-local [0,0,{x1 - x0:g},{y1 - y0:g}] bounds by {overflow:.2f} m; "
                "use one furnishing_coordinates mode consistently: building XY matches block.bounds_xy, "
                "room XY starts at that room's southwest corner"
            )
        if support is None:
            blocks_walking = (
                corners[:, 2].max() > room.floor_z + 0.15
                and corners[:, 2].min() < room.floor_z + 1.9
            )
            obstacles = list(portals) if blocks_walking else []
            for other in objects:
                if other.contained_in != room.id:
                    continue
                other_corners = _layout_object_corners(other)
                if (
                    min(corners[:, 2].max(), other_corners[:, 2].max())
                    <= max(corners[:, 2].min(), other_corners[:, 2].min()) + 0.03
                ):
                    continue
                obstacles.append(
                    (
                        other_corners[:, 0].min() - 0.03,
                        other_corners[:, 1].min() - 0.03,
                        other_corners[:, 0].max() + 0.03,
                        other_corners[:, 1].max() + 0.03,
                    )
                )
            target = (cx, cy)
            try:
                cx, cy = _nearest_clear_center(
                    target, (2 * half_x, 2 * half_y), [(x0, y0, x1, y1)], obstacles
                )
            except ValueError as exc:
                available = sorted(
                    _uncovered_rectangles((x0, y0, x1, y1), obstacles),
                    key=lambda rect: (rect[2] - rect[0]) * (rect[3] - rect[1]),
                    reverse=True,
                )[:8]
                detail = {
                    "room": room.id,
                    "object_id": item.id,
                    "category": item.category,
                    "room_local_bounds": [0, 0, round(x1 - x0, 3), round(y1 - y0, 3)],
                    "usable_width": round(x1 - x0, 3),
                    "usable_depth": round(y1 - y0, 3),
                    "input_center": [
                        item.center[0] + coordinate_origin[0],
                        item.center[1] + coordinate_origin[1],
                        item.center[2],
                    ],
                    "room_local_center": list(item.center),
                    "extent": list(item.extent),
                    "yaw": item.yaw,
                    "reserved_door_approaches": [
                        [
                            round(a - x0, 3),
                            round(b - y0, 3),
                            round(c - x0, 3),
                            round(d - y0, 3),
                        ]
                        for a, b, c, d in portals
                    ],
                    "available_floor_rectangles": [
                        {
                            "bounds": [
                                round(a - x0, 3),
                                round(b - y0, 3),
                                round(c - x0, 3),
                                round(d - y0, 3),
                            ],
                            "width": round(c - a, 3),
                            "depth": round(d - b, 3),
                        }
                        for a, b, c, d in available
                    ],
                    "existing_room_objects": [
                        other.id for other in objects if other.contained_in == room.id
                    ],
                }
                raise ValueError(
                    "cannot place furnishing; move or resize this object and preserve doorway approaches: "
                    + json.dumps(detail, ensure_ascii=False, separators=(",", ":"))
                    + "; "
                    + str(exc)
                ) from exc
            obj.center = (cx, cy, cz)
            if math.dist(target, (cx, cy)) > 1e-6:
                adjustments.append(
                    {
                        "entity": obj.id,
                        "rule": "keep_room_openings_and_furnishings_clear",
                        "from_xy": list(target),
                        "to_xy": [cx, cy],
                    }
                )
        shifts[item.id] = (cx - x0 - item.center[0], cy - y0 - item.center[1])
        compiled[item.id] = obj
        active.remove(item.id)
        objects.append(obj)
        return obj

    for item in items:
        compile_item(item)
    for obj in compiled.values():
        corners = _layout_object_corners(obj)
        if (
            corners[:, 2].min() < room.floor_z - 0.05
            or corners[:, 2].max() > room.ceiling_z + 0.05
            or any(
                not _point_in_polygon_or_boundary(tuple(point[:2]), room.floor_polygon)
                for point in corners
            )
        ):
            raise ValueError(f"furnishing {obj.id} must fit inside room {room.id}")
        support = next(
            (other for other in compiled.values() if other.id == obj.supported_by), None
        )
        if support is not None and not obj.fixed:
            _validate_child_footprint_on_support(obj, support, corners)
    _validate_room_passages(room, list(compiled.values()))


def _validate_room_passages(room: LayoutSpace, objects: list[LayoutObject]) -> None:
    """Keep a person-sized route between the room's model-chosen doorways."""
    portals = []
    portal_ids = []
    for opening in room.openings:
        if (
            opening.bottom_z <= room.floor_z + 0.25
            and opening.top_z >= room.floor_z + 1.7
        ):
            a, b = map(np.asarray, _opening_world_segment(room, opening))
            midpoint = (a + b) / 2
            direction = b - a
            inward = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
            portals.append(midpoint + inward * 0.35)
            portal_ids.append(opening.id)
    if len(portals) < 2:
        return
    xs, ys = zip(*room.floor_polygon)
    low = np.array([min(xs) + 0.35, min(ys) + 0.35])
    high = np.array([max(xs) - 0.35, max(ys) - 0.35])
    step = 0.20
    shape = np.maximum(1, np.ceil((high - low) / step).astype(int) + 1)
    axes = [np.linspace(low[i], high[i], shape[i]) for i in range(2)]
    occupied = np.zeros(tuple(shape), dtype=bool)
    object_masks = []
    for obj in objects:
        if (
            obj.center[2] + obj.extent_local[2] / 2 <= room.floor_z + 0.15
            or obj.center[2] - obj.extent_local[2] / 2 >= room.floor_z + 1.9
        ):
            continue
        corners = _layout_object_corners(obj)
        mask = (
            (axes[0][:, None] >= corners[:, 0].min() - 0.35)
            & (axes[0][:, None] <= corners[:, 0].max() + 0.35)
            & (axes[1][None, :] >= corners[:, 1].min() - 0.35)
            & (axes[1][None, :] <= corners[:, 1].max() + 0.35)
        )
        occupied |= mask
        object_masks.append(
            (
                obj,
                mask,
                corners[:, :2].min(axis=0) - 0.35,
                corners[:, :2].max(axis=0) + 0.35,
            )
        )
    cells = [
        tuple(int(np.argmin(np.abs(axes[i] - point[i]))) for i in range(2))
        for point in portals
    ]
    reached, pending = set(), [cells[0]]
    while pending:
        cell = pending.pop()
        if cell in reached or occupied[cell]:
            continue
        reached.add(cell)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            other = (cell[0] + dx, cell[1] + dy)
            if (
                0 <= other[0] < shape[0]
                and 0 <= other[1] < shape[1]
                and other not in reached
            ):
                pending.append(other)
    if any(cell not in reached for cell in cells):
        origin = np.array([min(xs), min(ys)])
        components = {}
        group = 0
        for first in cells:
            if occupied[first] or first in components:
                continue
            pending = [first]
            while pending:
                cell = pending.pop()
                if cell in components or occupied[cell]:
                    continue
                components[cell] = group
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    other = (cell[0] + dx, cell[1] + dy)
                    if (
                        0 <= other[0] < shape[0]
                        and 0 <= other[1] < shape[1]
                        and other not in components
                    ):
                        pending.append(other)
            group += 1
        doors = []
        for index, (point, cell) in enumerate(zip(portals, cells)):
            doors.append(
                {
                    "door_index": index,
                    "opening_id": portal_ids[index],
                    "approach_xy": [round(float(v), 3) for v in point - origin],
                    "sampled_xy": [
                        round(float(axes[axis][cell[axis]] - origin[axis]), 3)
                        for axis in range(2)
                    ],
                    "blocked_by": [
                        {"id": obj.id, "object": obj.category}
                        for obj, mask, _, _ in object_masks
                        if mask[cell]
                    ],
                    "approach_blocked_by": [
                        {"id": obj.id, "object": obj.category}
                        for obj, _, low, high in object_masks
                        if np.all(point >= low) and np.all(point <= high)
                    ],
                    "connected_group": components.get(cell),
                }
            )
        detail = {
            "minimum_walkway_width_m": 0.7,
            "coordinate_system": "XY relative to this room minimum corner",
            "door_approaches": [
                [round(float(v), 3) for v in point - origin] for point in portals
            ],
            "door_diagnostics": doors,
            "connected_door_groups": [
                [i for i, cell in enumerate(cells) if components.get(cell) == number]
                for number in range(group)
            ],
            "disconnected_door_pairs": [
                [i, j]
                for i in range(len(cells))
                for j in range(i + 1, len(cells))
                if components.get(cells[i]) is None
                or components.get(cells[i]) != components.get(cells[j])
            ],
            "actual_compiled_furnishings": [
                {
                    "object": obj.category,
                    "center_xy": [
                        round(float(v), 3) for v in np.asarray(obj.center[:2]) - origin
                    ],
                    "extent": list(obj.extent_local),
                    "yaw": obj.yaw,
                }
                for obj in objects
                if obj.center[2] + obj.extent_local[2] / 2 > room.floor_z + 0.15
                and obj.center[2] - obj.extent_local[2] / 2 < room.floor_z + 1.9
            ],
        }
        raise ValueError(
            f"furnishings in {room.id} block the walking route between doors; "
            "rearrange or resize whole objects to leave a continuous person-sized route: "
            + json.dumps(detail, ensure_ascii=False, separators=(",", ":"))
        )


def _compile_chunk_plan(plan: ChunkPlan, request: dict[str, Any]) -> GeneratedLayout:
    """Compile the planned geometry into world objects."""
    x0, y0, x1, y1 = map(float, request["bounds_xy"])
    prefix = f"c{request['chunk']['x']}_{request['chunk']['y']}"
    regional = request.get("regional_routes")
    adjustments = []
    contacts = _neighbor_area_contacts(request) if regional is None else []
    if regional is not None:
        plan = plan.model_copy(deep=True)
        plan.areas = [
            area
            for area in plan.areas
            if area.kind not in {"road", "footpath", "river"}
        ]
    incoming_kinds = {contact["kind"] for contact in contacts}
    planned_kinds = {area.kind for area in plan.areas}
    missing = incoming_kinds - planned_kinds
    if missing:
        raise ValueError(f"plan must continue incoming area kinds: {sorted(missing)}")
    for area in plan.areas:
        incoming_sides = {
            contact["side"] for contact in contacts if contact["kind"] == area.kind
        }
        if len(incoming_sides) == 1 and not any(
            exit.side not in incoming_sides for exit in area.exits
        ):
            raise ValueError(
                f"{area.kind} must create a new exit instead of ending at its incoming side"
            )

    first_contact = contacts[0] if contacts else None
    boundary_facts = _neighbor_boundary_facts(request)
    base_z = float(
        first_contact["floor_z"]
        if first_contact is not None
        else boundary_facts[0]["floor_z"]
        if boundary_facts
        else 0.0
    )
    entry_side: WorldSide = (
        first_contact["side"] if first_contact is not None else "south"
    )
    if first_contact is None and boundary_facts:
        start, end = boundary_facts[0]["shared_edge"]
        if abs(start[1] - y0) <= 1e-7 and abs(end[1] - y0) <= 1e-7:
            entry_side = "south"
        elif abs(start[1] - y1) <= 1e-7 and abs(end[1] - y1) <= 1e-7:
            entry_side = "north"
        elif abs(start[0] - x0) <= 1e-7 and abs(end[0] - x0) <= 1e-7:
            entry_side = "west"
        else:
            entry_side = "east"

    def height_at(x: float, y: float) -> float:
        if entry_side == "south":
            amount = (y - y0) / (y1 - y0)
        elif entry_side == "north":
            amount = (y1 - y) / (y1 - y0)
        elif entry_side == "west":
            amount = (x - x0) / (x1 - x0)
        else:
            amount = (x1 - x) / (x1 - x0)
        return base_z + plan.elevation_delta * amount

    building_bounds: tuple[float, float, float, float] | None = None
    if plan.building is not None:
        width = min(plan.building.size[0], x1 - x0 - 2.4)
        depth = min(plan.building.size[1], y1 - y0 - 2.4)
        if plan.building.blocks and (
            width < plan.building.size[0] or depth < plan.building.size[1]
        ):
            raise ValueError(
                "multi-block building envelope must fit this chunk with 1.2 m outdoor clearance"
            )
        west = plan.building.position.endswith("west")
        south = plan.building.position.startswith("south")
        bx0 = x0 + 1.2 if west else x1 - 1.2 - width
        by0 = y0 + 1.2 if south else y1 - 1.2 - depth
        building_bounds = (bx0, by0, bx0 + width, by0 + depth)
        target = tuple(
            request.get("building_center", (bx0 + width / 2, by0 + depth / 2))
        )
        bx, by = _nearest_clear_center(
            target,
            (width, depth),
            [(x0 + 1.2, y0 + 1.2, x1 - 1.2, y1 - 1.2)],
            [tuple(c["bounds_xy"]) for c in regional or []],
        )
        if (bx, by) != target:
            adjustments.append(
                {
                    "entity": "building",
                    "rule": "nearest_clear_bbox_placement",
                    "from_xy": target,
                    "to_xy": [bx, by],
                }
            )
        building_bounds = (
            bx - width / 2,
            by - depth / 2,
            bx + width / 2,
            by + depth / 2,
        )

    spaces: list[LayoutSpace] = []
    rooms = []
    if plan.building is not None and building_bounds is not None:
        bx0, by0, bx1, by1 = building_bounds
        rooms = _building_rooms(
            plan.building,
            building_bounds,
            prefix,
            height_at((bx0 + bx1) / 2, (by0 + by1) / 2),
        )

    def fact_on_entry(fact: dict[str, Any]) -> bool:
        start, end = fact["shared_edge"]
        if entry_side == "south":
            return abs(start[1] - y0) <= 1e-7 and abs(end[1] - y0) <= 1e-7
        if entry_side == "north":
            return abs(start[1] - y1) <= 1e-7 and abs(end[1] - y1) <= 1e-7
        if entry_side == "west":
            return abs(start[0] - x0) <= 1e-7 and abs(end[0] - x0) <= 1e-7
        return abs(start[0] - x1) <= 1e-7 and abs(end[0] - x1) <= 1e-7

    entry_facts = [fact for fact in boundary_facts if fact_on_entry(fact)]
    multiple_entry_levels = (
        len({round(float(fact["floor_z"]), 6) for fact in entry_facts}) > 1
    )
    if multiple_entry_levels and building_bounds is not None:
        raise ValueError(
            "multiple neighbor floor levels require building=null in this chunk"
        )

    if multiple_entry_levels:
        vertical_entry = entry_side in {"east", "west"}
        axis_low, axis_high = (y0, y1) if vertical_entry else (x0, x1)
        intervals = []
        for fact in entry_facts:
            start, end = fact["shared_edge"]
            first, second = (start[1], end[1]) if vertical_entry else (start[0], end[0])
            intervals.append(
                (min(first, second), max(first, second), float(fact["floor_z"]))
            )
        breakpoints = sorted(
            {
                axis_low,
                axis_high,
                *(value for low, high, _ in intervals for value in (low, high)),
            }
        )

        def boundary_height(value: float) -> float:
            for low, high, floor_z in intervals:
                if low - 1e-7 <= value <= high + 1e-7:
                    return floor_z
            lower = max(
                (item for item in intervals if item[1] < value),
                key=lambda item: item[1],
                default=None,
            )
            upper = min(
                (item for item in intervals if item[0] > value),
                key=lambda item: item[0],
                default=None,
            )
            if lower is None:
                return upper[2] if upper is not None else base_z
            if upper is None:
                return lower[2]
            amount = (value - lower[1]) / (upper[0] - lower[1])
            return lower[2] + amount * (upper[2] - lower[2])

        for index, (low, high) in enumerate(zip(breakpoints, breakpoints[1:])):
            low_z, high_z = boundary_height(low), boundary_height(high)
            if vertical_entry:
                polygon = [(x0, low), (x1, low), (x1, high), (x0, high)]
                heights = (
                    [
                        low_z,
                        low_z + plan.elevation_delta,
                        high_z + plan.elevation_delta,
                        high_z,
                    ]
                    if entry_side == "west"
                    else [
                        low_z + plan.elevation_delta,
                        low_z,
                        high_z,
                        high_z + plan.elevation_delta,
                    ]
                )
            else:
                polygon = [(low, y0), (high, y0), (high, y1), (low, y1)]
                heights = (
                    [
                        low_z,
                        high_z,
                        high_z + plan.elevation_delta,
                        low_z + plan.elevation_delta,
                    ]
                    if entry_side == "south"
                    else [
                        low_z + plan.elevation_delta,
                        high_z + plan.elevation_delta,
                        high_z,
                        low_z,
                    ]
                )
            spaces.append(
                LayoutSpace(
                    id=f"{prefix}_{plan.terrain_theme}_terrain_band_{index}",
                    kind="outdoor",
                    floor_polygon=polygon,
                    floor_z=min(heights),
                    floor_z_vertices=heights,
                    ceiling_z=max(heights) + 20.0,
                )
            )
    else:
        terrain_rectangles: list[tuple[str, tuple[float, float, float, float]]]
        if building_bounds is None:
            terrain_rectangles = [("terrain", (x0, y0, x1, y1))]
        elif plan.building.blocks:
            footprints = [
                (
                    r.floor_polygon[0][0],
                    r.floor_polygon[0][1],
                    r.floor_polygon[2][0],
                    r.floor_polygon[2][1],
                )
                for r in rooms
            ]
            terrain_rectangles = [
                (f"terrain_{index}", tuple(rect))
                for index, rect in enumerate(
                    _uncovered_rectangles((x0, y0, x1, y1), footprints)
                )
            ]
        else:
            bx0, by0, bx1, by1 = building_bounds
            terrain_rectangles = [
                ("south_terrain", (x0, y0, x1, by0)),
                ("north_terrain", (x0, by1, x1, y1)),
                ("west_terrain", (x0, by0, bx0, by1)),
                ("east_terrain", (bx1, by0, x1, by1)),
            ]
        for name, (rx0, ry0, rx1, ry1) in terrain_rectangles:
            polygon = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)]
            heights = [height_at(x, y) for x, y in polygon]
            spaces.append(
                LayoutSpace(
                    id=f"{prefix}_{plan.terrain_theme}_{name}",
                    kind="outdoor",
                    floor_polygon=polygon,
                    floor_z=min(heights),
                    floor_z_vertices=heights,
                    ceiling_z=max(heights) + 20.0,
                )
            )

    spaces.extend(rooms)

    def containing_space(x: float, y: float) -> LayoutSpace:
        point = (x, y)
        candidates = [
            space
            for space in spaces
            if _point_in_polygon_or_boundary(point, space.floor_polygon)
        ]
        return next(
            (space for space in candidates if space.kind == "indoor"), candidates[0]
        )

    objects: list[LayoutObject] = []

    def add_surface(
        area_index: int,
        area: PlannedArea,
        segment_index: int,
        center_x: float,
        center_y: float,
        extent_x: float,
        extent_y: float,
    ) -> None:
        support = containing_space(center_x, center_y)
        objects.append(
            LayoutObject(
                id=f"{prefix}_{area.kind}_{area_index}_{segment_index}",
                category=f"{area.kind}_surface",
                center=(center_x, center_y, support.floor_z + 0.03),
                extent_local=(max(0.2, extent_x), max(0.2, extent_y), 0.06),
                supported_by=f"{support.id}.floor",
                contained_in=support.id,
            )
        )

    center_x, center_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    for area_index, area in enumerate(plan.areas):
        incoming_sides = {
            contact["side"] for contact in contacts if contact["kind"] == area.kind
        }
        endpoints: list[tuple[WorldSide, float, float]] = [
            (
                contact["side"],
                (contact["low"] + contact["high"]) / 2.0,
                contact["high"] - contact["low"],
            )
            for contact in contacts
            if contact["kind"] == area.kind
        ]
        for exit in area.exits:
            if exit.side in incoming_sides:
                continue
            axis_low, axis_high = (
                (x0, x1) if exit.side in {"north", "south"} else (y0, y1)
            )
            endpoints.append(
                (exit.side, axis_low + exit.offset * (axis_high - axis_low), area.width)
            )
        if not endpoints:
            add_surface(area_index, area, 0, center_x, center_y, area.width, area.width)
            continue
        add_surface(area_index, area, 0, center_x, center_y, area.width, area.width)
        segment_index = 1
        for side, coordinate, width in endpoints:
            if side == "north":
                add_surface(
                    area_index,
                    area,
                    segment_index,
                    coordinate,
                    (center_y + y1) / 2.0,
                    width,
                    y1 - center_y,
                )
                segment_index += 1
                if abs(coordinate - center_x) > 1e-6:
                    add_surface(
                        area_index,
                        area,
                        segment_index,
                        (coordinate + center_x) / 2.0,
                        center_y,
                        abs(coordinate - center_x) + area.width,
                        area.width,
                    )
            elif side == "south":
                add_surface(
                    area_index,
                    area,
                    segment_index,
                    coordinate,
                    (center_y + y0) / 2.0,
                    width,
                    center_y - y0,
                )
                segment_index += 1
                if abs(coordinate - center_x) > 1e-6:
                    add_surface(
                        area_index,
                        area,
                        segment_index,
                        (coordinate + center_x) / 2.0,
                        center_y,
                        abs(coordinate - center_x) + area.width,
                        area.width,
                    )
            elif side == "east":
                add_surface(
                    area_index,
                    area,
                    segment_index,
                    (center_x + x1) / 2.0,
                    coordinate,
                    x1 - center_x,
                    width,
                )
                segment_index += 1
                if abs(coordinate - center_y) > 1e-6:
                    add_surface(
                        area_index,
                        area,
                        segment_index,
                        center_x,
                        (coordinate + center_y) / 2.0,
                        area.width,
                        abs(coordinate - center_y) + area.width,
                    )
            else:
                add_surface(
                    area_index,
                    area,
                    segment_index,
                    (center_x + x0) / 2.0,
                    coordinate,
                    center_x - x0,
                    width,
                )
                segment_index += 1
                if abs(coordinate - center_y) > 1e-6:
                    add_surface(
                        area_index,
                        area,
                        segment_index,
                        center_x,
                        (coordinate + center_y) / 2.0,
                        area.width,
                        abs(coordinate - center_y) + area.width,
                    )
            segment_index += 1

    for corridor_index, corridor in enumerate(regional or []):
        a, b, c, d = corridor["bounds_xy"]
        for space_index, space in enumerate(spaces):
            if space.kind != "outdoor":
                continue
            xs, ys = zip(*space.floor_polygon)
            lx, ly, hx, hy = (
                max(a, min(xs)),
                max(b, min(ys)),
                min(c, max(xs)),
                min(d, max(ys)),
            )
            if hx <= lx or hy <= ly:
                continue
            objects.append(
                LayoutObject(
                    id=f"{prefix}_regional_{corridor_index}_{space_index}",
                    category=f"{corridor['kind']}_surface",
                    center=((lx + hx) / 2, (ly + hy) / 2, space.floor_z + 0.03),
                    extent_local=(hx - lx, hy - ly, 0.06),
                    supported_by=f"{space.id}.floor",
                    contained_in=space.id,
                )
            )

    landmark_xy = {
        "southwest": (x0 + 0.22 * (x1 - x0), y0 + 0.22 * (y1 - y0)),
        "southeast": (x0 + 0.78 * (x1 - x0), y0 + 0.22 * (y1 - y0)),
        "northwest": (x0 + 0.22 * (x1 - x0), y0 + 0.78 * (y1 - y0)),
        "northeast": (x0 + 0.78 * (x1 - x0), y0 + 0.78 * (y1 - y0)),
        "center": (center_x, center_y),
    }
    for index, landmark in enumerate(plan.landmarks):
        if regional is not None and _is_linear_landmark(landmark.category):
            adjustments.append(
                {
                    "entity": f"{prefix}_landmark_{index}",
                    "rule": "omit_unplanned_linear_landmark",
                    "category": landmark.category,
                }
            )
            continue
        lx, ly = landmark.center_xy or landmark_xy[landmark.position]
        support = containing_space(
            min(x1 - 1e-6, max(x0 + 1e-6, lx)), min(y1 - 1e-6, max(y0 + 1e-6, ly))
        )
        extent = list(landmark.extent)
        if support.kind == "indoor":
            xs = [point[0] for point in support.floor_polygon]
            ys = [point[1] for point in support.floor_polygon]
            extent[0] = min(extent[0], max(xs) - min(xs) - 0.4)
            extent[1] = min(extent[1], max(ys) - min(ys) - 0.4)
            extent[2] = min(extent[2], support.ceiling_z - support.floor_z - 0.2)
        obstacles = [tuple(c["bounds_xy"]) for c in regional or []]
        obstacles.extend(
            (
                o.center[0] - o.extent_local[0] / 2,
                o.center[1] - o.extent_local[1] / 2,
                o.center[0] + o.extent_local[0] / 2,
                o.center[1] + o.extent_local[1] / 2,
            )
            for o in objects
            if not o.category.endswith("_surface")
        )
        allowed = []
        for space in spaces:
            if space.kind == support.kind:
                xs, ys = zip(*space.floor_polygon)
                allowed.append(
                    (min(xs) + 0.05, min(ys) + 0.05, max(xs) - 0.05, max(ys) - 0.05)
                )
        target = (lx, ly)
        lx, ly = _nearest_clear_center(target, tuple(extent[:2]), allowed, obstacles)
        support = containing_space(lx, ly)
        if (lx, ly) != target:
            adjustments.append(
                {
                    "entity": f"{prefix}_landmark_{index}",
                    "rule": "nearest_clear_bbox_placement",
                    "from_xy": target,
                    "to_xy": [lx, ly],
                }
            )
        objects.append(
            LayoutObject(
                id=f"{prefix}_landmark_{index}",
                category=landmark.category,
                center=(lx, ly, support.floor_z + extent[2] / 2.0),
                extent_local=tuple(extent),
                supported_by=f"{support.id}.floor",
                contained_in=support.id,
            )
        )

    for room_index, room in enumerate(rooms):
        furnishings = (
            plan.building.blocks[room_index].furnishings
            if plan.building.blocks
            else plan.building.furnishings
        )
        if plan.building.blocks and room_index == 0:
            furnishings = [*plan.building.furnishings, *furnishings]
        suffix = f"block_{room_index}_" if plan.building.blocks else ""
        origin = (
            plan.building.blocks[room_index].bounds_xy[:2]
            if plan.building.furnishing_coordinates == "building"
            and plan.building.blocks
            else (0, 0)
        )
        _compile_room_furnishings(
            room, furnishings, f"{prefix}_{suffix}", objects, adjustments, origin
        )

    for plant in vegetation_boxes(
        request.get("regional_plan", {"zones": []}),
        list(request["bounds_xy"]),
        request.get("generation_seed", 42),
    ):
        x, y = plant["center_xy"]
        support = containing_space(x, y)
        if support.kind != "outdoor":
            continue
        a, b, c, d = plant["bounds_xy"]
        if not all(
            _point_in_polygon_or_boundary(point, support.floor_polygon)
            for point in ((a, b), (a, d), (c, b), (c, d))
        ):
            continue
        obstacles = [c["bounds_xy"] for c in regional or []]
        obstacles.extend(
            [
                o.center[0] - o.extent_local[0] / 2,
                o.center[1] - o.extent_local[1] / 2,
                o.center[0] + o.extent_local[0] / 2,
                o.center[1] + o.extent_local[1] / 2,
            ]
            for o in objects
            if not o.category.endswith("_surface")
        )
        if any(
            rectangles_overlap(plant["bounds_xy"], obstacle, tolerance=0.15)
            for obstacle in obstacles
        ):
            continue
        objects.append(
            LayoutObject(
                id=f"{prefix}_{plant['id']}",
                category=plant["category"],
                center=(x, y, support.floor_z + plant["extent"][2] / 2),
                extent_local=tuple(plant["extent"]),
                supported_by=f"{support.id}.floor",
                contained_in=support.id,
            )
        )
    return GeneratedLayout(
        summary=plan.scene_type,
        spaces=spaces,
        objects=objects,
        placement_adjustments=adjustments,
    )


def _layout_object_corners(obj: LayoutObject) -> np.ndarray:
    """Return all eight corners, retaining the model's furniture orientation."""
    half = np.asarray(obj.extent_local, dtype=np.float64) / 2.0
    center = np.asarray(obj.center, dtype=np.float64)
    angle = math.radians(obj.yaw)
    rotation = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0],
            [math.sin(angle), math.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    return np.asarray(
        [
            center + rotation @ np.array((sx * half[0], sy * half[1], sz * half[2]))
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
    )


def _point_in_polygon_or_boundary(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
) -> bool:
    return any(
        _point_on_segment(point, start, polygon[(index + 1) % len(polygon)])
        for index, start in enumerate(polygon)
    ) or _point_in_polygon_strict(point, polygon)


def _validate_child_footprint_on_support(
    child: LayoutObject,
    support: LayoutObject,
    child_corners: np.ndarray,
) -> None:
    """Require the child bbox footprint to fit the supporter's top."""
    half_x = support.extent_local[0] / 2.0
    half_y = support.extent_local[1] / 2.0
    angle = math.radians(-support.yaw)
    relative = child_corners[:, :2] - np.asarray(support.center[:2])
    relative = relative @ np.array(
        [[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]
    )
    if np.any(np.abs(relative[:, 0]) > half_x + 0.03) or np.any(
        np.abs(relative[:, 1]) > half_y + 0.03
    ):
        raise ValueError(
            f"object {child.id} bbox footprint does not fit on support "
            f"{support.id} top rectangle"
        )


def _validate_layout_contract(layout: GeneratedLayout, request: dict[str, Any]) -> None:
    coord = request["chunk"]
    prefix = f"c{coord['x']}_{coord['y']}_"
    ids = [space.id for space in layout.spaces] + [obj.id for obj in layout.objects]
    if any(not value.startswith(prefix) for value in ids):
        raise ValueError(f"all generated IDs must start with {prefix}")
    x0, y0, x1, y1 = request["bounds_xy"]
    spaces_by_id = {space.id: space for space in layout.spaces}
    for space in layout.spaces:
        if space.floor_z_vertices is not None and len(space.floor_z_vertices) != len(
            space.floor_polygon
        ):
            raise ValueError(
                f"space {space.id} floor_z_vertices must match floor_polygon length"
            )
        floor_max = max(space.floor_z_vertices or [space.floor_z])
        if space.ceiling_z - floor_max < 2.4 - 1e-6:
            raise ValueError(
                f"space {space.id} has only "
                f"{space.ceiling_z - floor_max:.3f} m vertical clearance; "
                "every navigable indoor, outdoor, or transition space requires "
                "at least 2.4 m"
            )
        outside = [
            [x, y]
            for x, y in space.floor_polygon
            if not (x0 <= x <= x1 and y0 <= y <= y1)
        ]
        if outside:
            raise ValueError(
                f"space {space.id} has out-of-bounds vertices {outside}; "
                f"all x must be in [{x0}, {x1}] and all y in [{y0}, {y1}]"
            )
    for first_index, first in enumerate(layout.spaces):
        if first.kind == "transition":
            continue
        for second in layout.spaces[first_index + 1 :]:
            if second.kind == "transition":
                continue
            vertical_overlap = min(first.ceiling_z, second.ceiling_z) - max(
                first.floor_z,
                second.floor_z,
            )
            if vertical_overlap <= 1e-6:
                continue
            if _polygons_overlap_interior(first.floor_polygon, second.floor_polygon):
                raise ValueError(
                    f"non-transition spaces {first.id} and {second.id} overlap "
                    f"in both XY area and {vertical_overlap:.3f} m of Z; make "
                    "their polygons disjoint or separate their vertical intervals"
                )
    if len(layout.spaces) > 1:
        adjacency: dict[str, set[str]] = {space.id: set() for space in layout.spaces}
        for first_index, first in enumerate(layout.spaces):
            for second in layout.spaces[first_index + 1 :]:
                if _spaces_are_walkably_adjacent(first, second):
                    adjacency[first.id].add(second.id)
                    adjacency[second.id].add(first.id)
        reached: set[str] = set()
        pending = [layout.spaces[0].id]
        while pending:
            current = pending.pop()
            if current in reached:
                continue
            reached.add(current)
            pending.extend(adjacency[current] - reached)
        missing = sorted(set(adjacency) - reached)
        if missing:
            raise ValueError(
                f"space adjacency graph is disconnected; spaces {missing} are "
                "not reachable through positive-width passages. On a reversed "
                "shared wall, mirror the paired door offset as wall_length - "
                "other_offset - width; corner-only door contact does not count"
            )
    touching_ids = {fact["space_id"] for fact in _neighbor_boundary_facts(request)}
    neighbor_spaces = [
        LayoutSpace.model_validate(space)
        for neighbor in request.get("neighbor_context", [])
        for space in neighbor.get("spaces", [])
        if space["id"] in touching_ids
    ]
    if neighbor_spaces and not any(
        _spaces_are_walkably_adjacent(generated, neighbor)
        for generated in layout.spaces
        for neighbor in neighbor_spaces
    ):
        raise ValueError(
            "chunk has no walkable connection to neighbor_context; align paired "
            "door openings on an indoor/transition shared edge, or join two "
            "outdoor spaces along a positive-width boundary"
        )
    objects_by_id = {obj.id: obj for obj in layout.objects}
    for obj in layout.objects:
        corners = _layout_object_corners(obj)
        if (
            np.any(corners[:, 0] < x0 - 1e-6)
            or np.any(corners[:, 0] > x1 + 1e-6)
            or np.any(corners[:, 1] < y0 - 1e-6)
            or np.any(corners[:, 1] > y1 + 1e-6)
        ):
            raise ValueError(
                f"object {obj.id} bbox exceeds chunk bounds; every box corner "
                f"x must be in [{x0}, {x1}] and y in [{y0}, {y1}]"
            )
        containing_space = spaces_by_id.get(obj.contained_in)
        if containing_space is None:
            raise ValueError(
                f"object {obj.id} contained_in references missing space "
                f"{obj.contained_in}"
            )
        local_floor_z = floor_height_at(containing_space, np.asarray(obj.center[:2]))
        if local_floor_z is None or not (
            local_floor_z <= obj.center[2] <= containing_space.ceiling_z
        ):
            raise ValueError(
                f"object {obj.id} center Z {obj.center[2]} lies outside "
                f"space {containing_space.id} vertical bounds "
                f"[{local_floor_z}, {containing_space.ceiling_z}]"
            )
        outside_space = [
            [float(corner[0]), float(corner[1])]
            for corner in corners
            if not _point_in_polygon_or_boundary(
                (float(corner[0]), float(corner[1])),
                containing_space.floor_polygon,
            )
        ]
        if outside_space and not obj.category.endswith("_surface"):
            raise ValueError(
                f"object {obj.id} bbox does not fit inside contained_in "
                f"space {containing_space.id}; outside XY corners: {outside_space}"
            )
        object_bottom_z = float(corners[:, 2].min())
        object_top_z = float(corners[:, 2].max())
        if (
            object_bottom_z < local_floor_z - 0.05
            or object_top_z > containing_space.ceiling_z + 0.05
        ):
            raise ValueError(
                f"object {obj.id} vertical extent [{object_bottom_z}, "
                f"{object_top_z}] does not fit inside space "
                f"{containing_space.id} bounds [{local_floor_z}, "
                f"{containing_space.ceiling_z}]; enlarge the space or shorten "
                "or reposition the object"
            )
        if obj.fixed:
            continue
        if obj.supported_by.endswith(".floor"):
            support_space_id = obj.supported_by.removesuffix(".floor")
            support_space = spaces_by_id.get(support_space_id)
            if support_space is None:
                raise ValueError(
                    f"object {obj.id} supported_by references missing floor "
                    f"{obj.supported_by}"
                )
            support_floor_z = floor_height_at(support_space, np.asarray(obj.center[:2]))
            if support_floor_z is None or abs(object_bottom_z - support_floor_z) > 0.05:
                raise ValueError(
                    f"object {obj.id} penetrates or floats above {obj.supported_by}: "
                    f"bbox bottom Z is {object_bottom_z}, but floor Z is "
                    f"{support_floor_z}"
                )
        else:
            support = objects_by_id.get(obj.supported_by)
            if support is None:
                raise ValueError(
                    f"object {obj.id} supported_by references missing object "
                    f"{obj.supported_by}"
                )
            support_top_z = float(_layout_object_corners(support)[:, 2].max())
            if abs(object_bottom_z - support_top_z) > 0.05:
                raise ValueError(
                    f"object {obj.id} penetrates or floats above support {support.id}: "
                    f"bbox bottom Z is {object_bottom_z}, but support top Z "
                    f"is {support_top_z}"
                )
            _validate_child_footprint_on_support(obj, support, corners)


def _point_on_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
    epsilon: float = 1e-9,
) -> bool:
    cross = (point[0] - start[0]) * (end[1] - start[1]) - (point[1] - start[1]) * (
        end[0] - start[0]
    )
    if abs(cross) > epsilon:
        return False
    dot = (point[0] - start[0]) * (point[0] - end[0]) + (point[1] - start[1]) * (
        point[1] - end[1]
    )
    return dot <= epsilon


def _point_in_polygon_strict(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
) -> bool:
    for index, start in enumerate(polygon):
        if _point_on_segment(point, start, polygon[(index + 1) % len(polygon)]):
            return False
    inside = False
    x, y = point
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        if (y1 > y) != (y2 > y):
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing_x:
                inside = not inside
    return inside


def _proper_segments_cross(
    first_start: tuple[float, float],
    first_end: tuple[float, float],
    second_start: tuple[float, float],
    second_end: tuple[float, float],
    epsilon: float = 1e-9,
) -> bool:
    def orientation(
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = orientation(first_start, first_end, second_start)
    o2 = orientation(first_start, first_end, second_end)
    o3 = orientation(second_start, second_end, first_start)
    o4 = orientation(second_start, second_end, first_end)
    return o1 * o2 < -epsilon and o3 * o4 < -epsilon


def _polygon_probe_points(
    polygon: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    probes = list(polygon)
    probes.extend(
        (
            (start[0] + polygon[(index + 1) % len(polygon)][0]) / 2.0,
            (start[1] + polygon[(index + 1) % len(polygon)][1]) / 2.0,
        )
        for index, start in enumerate(polygon)
    )
    probes.append(
        (
            sum(point[0] for point in polygon) / len(polygon),
            sum(point[1] for point in polygon) / len(polygon),
        )
    )
    return probes


def _polygons_overlap_interior(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
) -> bool:
    if any(
        _point_in_polygon_strict(point, second)
        for point in _polygon_probe_points(first)
    ):
        return True
    if any(
        _point_in_polygon_strict(point, first)
        for point in _polygon_probe_points(second)
    ):
        return True
    for first_index, first_start in enumerate(first):
        first_end = first[(first_index + 1) % len(first)]
        for second_index, second_start in enumerate(second):
            second_end = second[(second_index + 1) % len(second)]
            if _proper_segments_cross(first_start, first_end, second_start, second_end):
                return True
    return False


def _segments_share_positive_length(
    first_start: tuple[float, float],
    first_end: tuple[float, float],
    second_start: tuple[float, float],
    second_end: tuple[float, float],
    epsilon: float = 1e-9,
) -> bool:
    first_vector = (first_end[0] - first_start[0], first_end[1] - first_start[1])
    second_vector = (second_end[0] - second_start[0], second_end[1] - second_start[1])
    cross_vectors = (
        first_vector[0] * second_vector[1] - first_vector[1] * second_vector[0]
    )
    cross_offset = first_vector[0] * (second_start[1] - first_start[1]) - first_vector[
        1
    ] * (second_start[0] - first_start[0])
    if abs(cross_vectors) > epsilon or abs(cross_offset) > epsilon:
        return False
    axis = 0 if abs(first_vector[0]) >= abs(first_vector[1]) else 1
    first_interval = sorted((first_start[axis], first_end[axis]))
    second_interval = sorted((second_start[axis], second_end[axis]))
    return (
        min(first_interval[1], second_interval[1])
        - max(first_interval[0], second_interval[0])
        > epsilon
    )


def _polygons_share_boundary_length(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
) -> bool:
    for first_index, first_start in enumerate(first):
        first_end = first[(first_index + 1) % len(first)]
        for second_index, second_start in enumerate(second):
            second_end = second[(second_index + 1) % len(second)]
            if _segments_share_positive_length(
                first_start,
                first_end,
                second_start,
                second_end,
            ):
                return True
    return False


def _shared_edge_overlap(
    first: LayoutSpace,
    second: LayoutSpace,
) -> tuple[int, int, tuple[float, float], tuple[float, float]] | None:
    for first_index, first_start in enumerate(first.floor_polygon):
        first_end = first.floor_polygon[(first_index + 1) % len(first.floor_polygon)]
        for second_index, second_start in enumerate(second.floor_polygon):
            second_end = second.floor_polygon[
                (second_index + 1) % len(second.floor_polygon)
            ]
            if not _segments_share_positive_length(
                first_start, first_end, second_start, second_end
            ):
                continue
            axis = (
                0
                if abs(first_end[0] - first_start[0])
                >= abs(first_end[1] - first_start[1])
                else 1
            )
            low = max(
                min(first_start[axis], first_end[axis]),
                min(second_start[axis], second_end[axis]),
            )
            high = min(
                max(first_start[axis], first_end[axis]),
                max(second_start[axis], second_end[axis]),
            )
            if axis == 0:
                return (
                    first_index,
                    second_index,
                    (low, first_start[1]),
                    (high, first_start[1]),
                )
            return (
                first_index,
                second_index,
                (first_start[0], low),
                (first_start[0], high),
            )
    return None


def _opening_world_segment(
    space: LayoutSpace,
    opening: LayoutOpening,
) -> tuple[tuple[float, float], tuple[float, float]]:
    start = np.asarray(space.floor_polygon[opening.host_wall_index], dtype=np.float64)
    end = np.asarray(
        space.floor_polygon[(opening.host_wall_index + 1) % len(space.floor_polygon)],
        dtype=np.float64,
    )
    direction = (end - start) / np.linalg.norm(end - start)
    first = start + direction * opening.offset_along_wall
    second = first + direction * opening.width
    return tuple(first), tuple(second)


def _space_has_opening_on_shared_edge(first: LayoutSpace, second: LayoutSpace) -> bool:
    overlap = _shared_edge_overlap(first, second)
    if overlap is None:
        return False
    first_index, _, shared_start, shared_end = overlap
    for opening in first.openings:
        opening_start, opening_end = _opening_world_segment(first, opening)
        if (
            opening.host_wall_index != first_index
            or not _segments_share_positive_length(
                opening_start, opening_end, shared_start, shared_end
            )
            or opening.top_z - opening.bottom_z < 1.7
        ):
            continue
        midpoint = (np.asarray(opening_start) + np.asarray(opening_end)) / 2.0
        first_floor = floor_height_at(first, midpoint)
        second_floor = floor_height_at(second, midpoint)
        if (
            first_floor is not None
            and second_floor is not None
            and abs(first_floor - second_floor) <= MAX_STEP_HEIGHT + 1e-7
        ):
            return True
    return False


def _spaces_share_paired_opening(first: LayoutSpace, second: LayoutSpace) -> bool:
    for first_opening in first.openings:
        first_start, first_end = _opening_world_segment(first, first_opening)
        for second_opening in second.openings:
            second_start, second_end = _opening_world_segment(second, second_opening)
            if (
                _segments_share_positive_length(
                    first_start, first_end, second_start, second_end
                )
                and min(first_opening.top_z, second_opening.top_z)
                - max(first_opening.bottom_z, second_opening.bottom_z)
                >= 1.7
            ):
                midpoint = np.mean(
                    np.asarray([first_start, first_end, second_start, second_end]),
                    axis=0,
                )
                first_floor = floor_height_at(first, midpoint)
                second_floor = floor_height_at(second, midpoint)
                if (
                    first_floor is not None
                    and second_floor is not None
                    and abs(first_floor - second_floor) <= MAX_STEP_HEIGHT + 1e-7
                ):
                    return True
    return False


def _spaces_are_walkably_adjacent(first: LayoutSpace, second: LayoutSpace) -> bool:
    overlap_area = _polygons_overlap_interior(first.floor_polygon, second.floor_polygon)
    shared_edge = _polygons_share_boundary_length(
        first.floor_polygon, second.floor_polygon
    )
    if not (overlap_area or shared_edge):
        return False
    vertical_overlap = min(first.ceiling_z, second.ceiling_z) - max(
        first.floor_z,
        second.floor_z,
    )
    if overlap_area and vertical_overlap > 1e-6:
        return True
    if overlap_area and abs(vertical_overlap) <= 1e-6:
        return first.kind == "transition" or second.kind == "transition"
    if vertical_overlap <= 1e-6:
        return False
    if first.kind == second.kind == "outdoor":
        overlap = _shared_edge_overlap(first, second)
        if overlap is None:
            return False
        midpoint = (np.asarray(overlap[2]) + np.asarray(overlap[3])) / 2.0
        first_floor = floor_height_at(first, midpoint)
        second_floor = floor_height_at(second, midpoint)
        return (
            first_floor is not None
            and second_floor is not None
            and abs(first_floor - second_floor) <= MAX_STEP_HEIGHT + 1e-7
        )
    if first.kind == "outdoor":
        return _space_has_opening_on_shared_edge(second, first)
    if second.kind == "outdoor":
        return _space_has_opening_on_shared_edge(first, second)
    return _spaces_share_paired_opening(first, second)


def _normalize_floor_support(layout: GeneratedLayout) -> list[dict[str, Any]]:
    """Resolve exact OBB contact for floor and object supports deterministically."""
    spaces_by_id = {space.id: space for space in layout.spaces}
    objects_by_id = {obj.id: obj for obj in layout.objects}
    corrections: list[dict[str, Any]] = []
    normalized: set[str] = set()
    active: set[str] = set()

    def normalize(obj: LayoutObject) -> None:
        if obj.id in normalized:
            return
        if obj.fixed:
            normalized.add(obj.id)
            return
        if obj.id in active:
            return
        active.add(obj.id)
        corners = _layout_object_corners(obj)
        current_bottom_z = float(corners[:, 2].min())
        rule: str | None = None
        target_bottom_z: float | None = None
        if obj.supported_by.endswith(".floor"):
            support_space = spaces_by_id.get(obj.supported_by.removesuffix(".floor"))
            if support_space is not None:
                rule = "space_floor_contact"
                target_bottom_z = floor_height_at(
                    support_space, np.asarray(obj.center[:2])
                )
        else:
            support = objects_by_id.get(obj.supported_by)
            if support is not None:
                normalize(support)
                rule = "object_bbox_top_contact"
                target_bottom_z = float(_layout_object_corners(support)[:, 2].max())
        if target_bottom_z is not None:
            expected_center_z = float(
                round(
                    obj.center[2] + target_bottom_z - current_bottom_z,
                    9,
                )
            )
            if abs(obj.center[2] - expected_center_z) > 1e-9:
                old_center_z = obj.center[2]
                obj.center = (obj.center[0], obj.center[1], expected_center_z)
                corrections.append(
                    {
                        "object_id": obj.id,
                        "rule": rule,
                        "support_id": obj.supported_by,
                        "from_center_z": old_center_z,
                        "to_center_z": expected_center_z,
                    }
                )
        active.remove(obj.id)
        normalized.add(obj.id)

    for obj in layout.objects:
        normalize(obj)
    return corrections


def _normalize_space_headroom(layout: GeneratedLayout) -> list[dict[str, Any]]:
    """Raise ceilings when a sloped floor leaves less than 2.4 m clearance."""
    corrections: list[dict[str, Any]] = []
    for space in layout.spaces:
        if space.floor_z_vertices is not None:
            minimum_floor_z = min(space.floor_z_vertices)
            if abs(space.floor_z - minimum_floor_z) > 1e-9:
                old_floor_z = space.floor_z
                space.floor_z = minimum_floor_z
                corrections.append(
                    {
                        "space_id": space.id,
                        "rule": "floor_z_minimum",
                        "from_floor_z": old_floor_z,
                        "to_floor_z": space.floor_z,
                    }
                )
        required = max(
            max(space.floor_z_vertices or [space.floor_z]) + 2.4,
            max(
                (
                    obj.center[2] + obj.extent_local[2] / 2.0
                    for obj in layout.objects
                    if obj.contained_in == space.id
                ),
                default=float("-inf"),
            ),
        )
        if space.ceiling_z >= required - 1e-9:
            continue
        old_ceiling_z = space.ceiling_z
        space.ceiling_z = float(round(required, 9))
        corrections.append(
            {
                "space_id": space.id,
                "rule": "minimum_headroom",
                "from_ceiling_z": old_ceiling_z,
                "to_ceiling_z": space.ceiling_z,
            }
        )
    return corrections


def _normalize_terrain_seams(
    layout: GeneratedLayout,
    request: dict[str, Any],
) -> list[dict[str, Any]]:
    """Make generated outdoor/transition doorway edges physically walkable."""
    corrections: list[dict[str, Any]] = []

    def align(first: LayoutSpace, second: LayoutSpace, generated_ids: set[str]) -> None:
        overlap = _shared_edge_overlap(first, second)
        if overlap is None:
            return
        first_wall, second_wall, overlap_start, overlap_end = overlap
        midpoint = (np.asarray(overlap_start) + np.asarray(overlap_end)) / 2.0
        first_floor = floor_height_at(first, midpoint)
        second_floor = floor_height_at(second, midpoint)
        if (
            first_floor is None
            or second_floor is None
            or abs(first_floor - second_floor) <= MAX_STEP_HEIGHT + 1e-7
        ):
            return
        candidates = [
            (space, wall, other)
            for space, wall, other in (
                (first, first_wall, second),
                (second, second_wall, first),
            )
            if space.id in generated_ids and space.kind in {"outdoor", "transition"}
        ]
        adjustable, wall_index, fixed = min(
            candidates,
            key=lambda candidate: 0 if candidate[0].kind == "outdoor" else 1,
            default=(None, None, None),
        )
        if adjustable is None or wall_index is None or fixed is None:
            raise ValueError(
                f"shared edge {first.id}<->{second.id} has an unwalkable "
                f"{abs(first_floor - second_floor):.3f} m step; add a transition space"
            )
        heights = list(
            adjustable.floor_z_vertices
            or [adjustable.floor_z] * len(adjustable.floor_polygon)
        )
        changed = False
        for vertex_index in (
            wall_index,
            (wall_index + 1) % len(adjustable.floor_polygon),
        ):
            target = floor_height_at(
                fixed, np.asarray(adjustable.floor_polygon[vertex_index])
            )
            if target is not None and abs(heights[vertex_index] - target) > 1e-9:
                heights[vertex_index] = float(target)
                changed = True
        if changed:
            adjustable.floor_z_vertices = heights
            adjustable.floor_z = min(heights)
            corrections.append(
                {
                    "space_id": adjustable.id,
                    "rule": "walkable_terrain_seam",
                    "other_space_id": fixed.id,
                    "wall_index": wall_index,
                }
            )

    generated_ids = {space.id for space in layout.spaces}
    for first_index, first in enumerate(layout.spaces):
        for second in layout.spaces[first_index + 1 :]:
            align(first, second, generated_ids)
    for generated in layout.spaces:
        for neighbor in request.get("neighbor_context", []):
            for raw_space in neighbor.get("spaces", []):
                align(generated, LayoutSpace.model_validate(raw_space), generated_ids)
    return corrections


def _normalize_passages(
    layout: GeneratedLayout,
    request: dict[str, Any],
) -> list[dict[str, Any]]:
    """Cut aligned doors into shared walls and reserve doors at chunk edges."""
    corrections: list[dict[str, Any]] = []

    def add_door(
        space: LayoutSpace,
        wall_index: int,
        world_start: tuple[float, float],
        world_end: tuple[float, float],
        other_id: str,
        bottom_z: float,
    ) -> None:
        wall_start = np.asarray(space.floor_polygon[wall_index], dtype=np.float64)
        wall_end = np.asarray(
            space.floor_polygon[(wall_index + 1) % len(space.floor_polygon)],
            dtype=np.float64,
        )
        direction = (wall_end - wall_start) / np.linalg.norm(wall_end - wall_start)
        projections = [
            float(np.dot(np.asarray(point, dtype=np.float64) - wall_start, direction))
            for point in (world_start, world_end)
        ]
        offset = min(projections)
        width = abs(projections[1] - projections[0])
        top_z = min(space.ceiling_z, bottom_z + 2.2)
        if width < 0.8 or top_z - bottom_z < 1.7:
            return
        opening = LayoutOpening(
            id=f"{space.id}_auto_door_{wall_index}_{len(space.openings)}",
            host_wall_index=wall_index,
            offset_along_wall=round(offset, 6),
            width=round(width, 6),
            bottom_z=round(bottom_z, 6),
            top_z=round(top_z, 6),
        )
        space.openings.append(opening)
        corrections.append(
            {
                "space_id": space.id,
                "rule": "aligned_passage",
                "other_space_id": other_id,
                "opening_id": opening.id,
            }
        )

    def centered_portal(
        overlap_start: tuple[float, float],
        overlap_end: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        start = np.asarray(overlap_start, dtype=np.float64)
        end = np.asarray(overlap_end, dtype=np.float64)
        length = float(np.linalg.norm(end - start))
        width = min(1.5, length * 0.6)
        direction = (end - start) / length
        first = start + direction * ((length - width) / 2.0)
        second = first + direction * width
        return tuple(first), tuple(second)

    for first_index, first in enumerate(layout.spaces):
        for second in layout.spaces[first_index + 1 :]:
            overlap = _shared_edge_overlap(first, second)
            if overlap is None or first.kind == second.kind == "outdoor":
                continue
            first_wall, second_wall, overlap_start, overlap_end = overlap
            portal_start, portal_end = centered_portal(overlap_start, overlap_end)
            midpoint = (np.asarray(portal_start) + np.asarray(portal_end)) / 2.0
            first_floor = floor_height_at(first, midpoint)
            second_floor = floor_height_at(second, midpoint)
            if first_floor is None or second_floor is None:
                continue
            bottom_z = max(first_floor, second_floor)
            if first.kind != "outdoor" and not first.openings:
                add_door(
                    first, first_wall, portal_start, portal_end, second.id, bottom_z
                )
            if second.kind != "outdoor" and not second.openings:
                add_door(
                    second, second_wall, portal_start, portal_end, first.id, bottom_z
                )

    reached = {layout.spaces[0].id}
    while True:
        expanded = reached | {
            second.id
            for first in layout.spaces
            if first.id in reached
            for second in layout.spaces
            if _spaces_are_walkably_adjacent(first, second)
        }
        if expanded == reached:
            break
        reached = expanded
    for courtyard in layout.spaces:
        if courtyard.kind != "outdoor" or courtyard.id in reached:
            continue
        candidates = []
        for room in layout.spaces:
            if room.kind != "indoor" or room.id not in reached:
                continue
            shared = _shared_edge_overlap(room, courtyard)
            if shared and math.dist(shared[2], shared[3]) >= 1.4:
                candidates.append((math.dist(shared[2], shared[3]), room, shared))
        if candidates:
            _, room, (wall, _, start, end) = max(candidates, key=lambda item: item[0])
            first, second = centered_portal(start, end)
            add_door(
                room,
                wall,
                first,
                second,
                courtyard.id,
                max(room.floor_z, courtyard.floor_z),
            )
            reached.add(courtyard.id)

    neighbor_spaces = [
        LayoutSpace.model_validate(space)
        for neighbor in request.get("neighbor_context", [])
        for space in neighbor.get("spaces", [])
    ]
    for generated in layout.spaces:
        for neighbor in neighbor_spaces:
            overlap = _shared_edge_overlap(generated, neighbor)
            if overlap is None or generated.kind == neighbor.kind == "outdoor":
                continue
            generated_wall, neighbor_wall, overlap_start, overlap_end = overlap
            reference = next(
                (
                    opening
                    for opening in neighbor.openings
                    if opening.host_wall_index == neighbor_wall
                    and _segments_share_positive_length(
                        *_opening_world_segment(neighbor, opening),
                        overlap_start,
                        overlap_end,
                    )
                ),
                None,
            )
            if reference is not None:
                portal_start, portal_end = _opening_world_segment(neighbor, reference)
                midpoint = (np.asarray(portal_start) + np.asarray(portal_end)) / 2.0
                generated_floor = floor_height_at(generated, midpoint)
                bottom_z = max(
                    reference.bottom_z,
                    generated.floor_z if generated_floor is None else generated_floor,
                )
            elif neighbor.kind == "outdoor":
                portal_start, portal_end = centered_portal(overlap_start, overlap_end)
                midpoint = (np.asarray(portal_start) + np.asarray(portal_end)) / 2.0
                bottom_z = float(
                    floor_height_at(generated, midpoint) or generated.floor_z
                )
            else:
                continue
            if generated.kind != "outdoor":
                add_door(
                    generated,
                    generated_wall,
                    portal_start,
                    portal_end,
                    neighbor.id,
                    bottom_z,
                )

    x0, y0, x1, y1 = request["bounds_xy"]
    for space in layout.spaces:
        if space.kind == "outdoor":
            continue
        for wall_index, start in enumerate(space.floor_polygon):
            end = space.floor_polygon[(wall_index + 1) % len(space.floor_polygon)]
            on_frontier = (
                abs(start[0] - end[0]) <= 1e-7
                and (abs(start[0] - x0) <= 1e-7 or abs(start[0] - x1) <= 1e-7)
            ) or (
                abs(start[1] - end[1]) <= 1e-7
                and (abs(start[1] - y0) <= 1e-7 or abs(start[1] - y1) <= 1e-7)
            )
            if not on_frontier or any(
                opening.host_wall_index == wall_index for opening in space.openings
            ):
                continue
            portal_start, portal_end = centered_portal(start, end)
            midpoint = (np.asarray(portal_start) + np.asarray(portal_end)) / 2.0
            bottom_z = float(floor_height_at(space, midpoint) or space.floor_z)
            add_door(
                space, wall_index, portal_start, portal_end, "future_chunk", bottom_z
            )
    return corrections


def opening_frame_objects(spaces: list[Any]) -> list[dict[str, Any]]:
    """Trim real openings outside their clear area, once per shared doorway."""
    objects: list[dict[str, Any]] = []
    seen = set()
    for raw in spaces:
        room = LayoutSpace.model_validate(
            raw.model_dump() if hasattr(raw, "model_dump") else raw
        )
        if room.kind != "indoor":
            continue
        for number, opening in enumerate(room.openings):
            origin = np.asarray(room.floor_polygon[opening.host_wall_index])
            end = np.asarray(
                room.floor_polygon[
                    (opening.host_wall_index + 1) % len(room.floor_polygon)
                ]
            )
            length = float(np.linalg.norm(end - origin))
            direction = (end - origin) / length
            if opening.width >= length - 0.05 or opening.top_z >= room.ceiling_z - 0.02:
                continue
            a, b = _opening_world_segment(room, opening)
            key = (
                tuple(
                    sorted(tuple(round(float(v), 5) for v in point) for point in (a, b))
                ),
                round(opening.bottom_z, 5),
                round(opening.top_z, 5),
            )
            if key in seen:
                continue
            seen.add(key)
            window = opening.bottom_z > room.floor_z + 0.3
            category = "window_frame_surface" if window else "door_frame_surface"
            trim, depth = (0.055, 0.006) if window else (0.065, 0.006)
            start, finish = (
                opening.offset_along_wall,
                opening.offset_along_wall + opening.width,
            )
            bottom, top = opening.bottom_z, opening.top_z
            color = tuple(
                max(45, min(145, round(channel * 0.53)))
                for channel in (room.wall_color or (218, 195, 162))
            )
            pieces = [
                ("left", start - trim / 2, trim, (bottom + top) / 2, top - bottom),
                ("right", finish + trim / 2, trim, (bottom + top) / 2, top - bottom),
                (
                    "top",
                    (start + finish) / 2,
                    opening.width + 2 * trim,
                    top + trim / 2,
                    trim,
                ),
            ]
            if window:
                pieces.append(
                    (
                        "sill",
                        (start + finish) / 2,
                        opening.width + 2 * trim,
                        bottom - trim / 2,
                        trim,
                    )
                )
            for label, along, width, z, height in pieces:
                xy = origin + direction * along
                objects.append(
                    {
                        "id": f"{room.id}_opening_{number}_frame_{label}",
                        "category": category,
                        "center": [float(xy[0]), float(xy[1]), z],
                        "extent_local": [width, depth, height],
                        "rotation": {
                            "yaw": math.degrees(math.atan2(direction[1], direction[0])),
                            "pitch": 0,
                            "roll": 0,
                        },
                        "appearance": {"color": color},
                        "relations": {
                            "supported_by": None,
                            "contained_in": room.id,
                            "attached_to": [room.id],
                        },
                    }
                )
    return objects


def _scene_document(
    layout: GeneratedLayout,
    request: dict[str, Any],
    *,
    include_opening_frames: bool = True,
) -> dict[str, Any]:
    surface_colors = {
        "road_surface": (48, 50, 54),
        "footpath_surface": (132, 103, 68),
        "river_surface": (42, 112, 170),
        "plaza_surface": (157, 148, 126),
        "garden_surface": (61, 119, 54),
        "field_surface": (143, 142, 60),
        "yard_surface": (116, 126, 92),
    }
    objects = []
    for obj in layout.objects:
        entry: dict[str, Any] = {
            "id": obj.id,
            "category": obj.category,
            "center": list(obj.center),
            "extent_local": list(obj.extent_local),
            "rotation": {"yaw": obj.yaw, "pitch": 0.0, "roll": 0.0},
            "relations": {
                "supported_by": None if obj.fixed else obj.supported_by,
                "contained_in": obj.contained_in,
                "attached_to": (
                    [
                        obj.contained_in
                        if obj.supported_by.endswith(".floor")
                        else obj.supported_by
                    ]
                    if obj.fixed
                    else []
                ),
            },
        }
        if obj.mass is not None:
            entry["physics"] = {"mass": obj.mass}
        if obj.color is not None:
            entry["appearance"] = {"color": obj.color}
        elif obj.category in surface_colors:
            entry["appearance"] = {"color": surface_colors[obj.category]}
        objects.append(entry)
    if include_opening_frames:
        objects.extend(opening_frame_objects(layout.spaces))
    coord = request["chunk"]
    space_priority = {"indoor": 2, "outdoor": 1, "transition": 0}
    object_counts = {
        space.id: sum(obj.contained_in == space.id for obj in layout.objects)
        for space in layout.spaces
    }
    camera_space = max(
        layout.spaces,
        key=lambda space: (
            object_counts[space.id],
            space_priority[space.kind],
            -space.floor_z,
            space.id,
        ),
    )
    camera_x, camera_y = _interior_camera_xy(camera_space.floor_polygon)
    camera_floor_z = floor_height_at(camera_space, np.asarray([camera_x, camera_y]))
    camera_floor_z = camera_space.floor_z if camera_floor_z is None else camera_floor_z
    camera_z = camera_floor_z + min(
        1.7,
        camera_space.ceiling_z - camera_floor_z - 0.2,
    )
    visible_targets = [
        obj for obj in layout.objects if obj.contained_in == camera_space.id
    ]
    camera_yaw = 0.0
    camera_pitch = 0.0
    if visible_targets:
        target = np.mean(
            np.asarray([obj.center for obj in visible_targets], dtype=np.float64),
            axis=0,
        )
        dx = float(target[0] - camera_x)
        dy = float(target[1] - camera_y)
        horizontal_distance = float(np.hypot(dx, dy))
        if horizontal_distance > 0.25:
            camera_yaw = float(np.degrees(np.arctan2(dx, dy)))
            camera_pitch = float(
                np.degrees(
                    np.arctan2(
                        target[2] - camera_z,
                        horizontal_distance,
                    )
                )
            )
    return {
        "world": {
            "id": f"generated_chunk_{coord['x']}_{coord['y']}",
            "coordinate_system": {
                "handedness": "right",
                "up_axis": "z",
                "unit": "meter",
            },
            "spaces": [space.model_dump(mode="json") for space in layout.spaces],
            "objects": objects,
            "camera_start": {
                "position": [camera_x, camera_y, camera_z],
                "orientation": {
                    "yaw": camera_yaw,
                    "pitch": camera_pitch,
                    "roll": 0.0,
                },
                "horizontal_fov_deg": 90.0,
                "display_resolution": [960, 540],
                "render_resolution": [1280, 720],
                "near": 0.05,
                "far": 100.0,
            },
        }
    }


def _interior_camera_xy(
    polygon: list[tuple[float, float]],
) -> tuple[float, float]:
    """Choose a deterministic interior camera point, including for concave rooms."""
    centroid = (
        sum(point[0] for point in polygon) / len(polygon),
        sum(point[1] for point in polygon) / len(polygon),
    )
    if _point_in_polygon_strict(centroid, polygon):
        return centroid

    min_x = min(point[0] for point in polygon)
    max_x = max(point[0] for point in polygon)
    min_y = min(point[1] for point in polygon)
    max_y = max(point[1] for point in polygon)
    candidates: list[tuple[float, float, float]] = []
    for x_index in range(1, 25):
        x = min_x + (max_x - min_x) * x_index / 25.0
        for y_index in range(1, 25):
            y = min_y + (max_y - min_y) * y_index / 25.0
            point = (x, y)
            if not _point_in_polygon_strict(point, polygon):
                continue
            clearance = min(
                _point_segment_distance_squared(
                    point,
                    start,
                    polygon[(edge_index + 1) % len(polygon)],
                )
                for edge_index, start in enumerate(polygon)
            )
            candidates.append((clearance, x, y))
    if candidates:
        _, x, y = max(candidates)
        return x, y
    return centroid


def _point_segment_distance_squared(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared <= 1e-18:
        return (point[0] - start[0]) ** 2 + (point[1] - start[1]) ** 2
    amount = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared
    amount = min(1.0, max(0.0, amount))
    nearest_x = start[0] + amount * dx
    nearest_y = start[1] + amount * dy
    return (point[0] - nearest_x) ** 2 + (point[1] - nearest_y) ** 2


def compile_plan(plan, x, y, world_request=None):
    request = {
        "chunk": {"x": x, "y": y},
        "bounds_xy": [16 * x, 16 * y, 16 * x + 16, 16 * y + 16],
        "neighbor_context": [],
        "regional_routes": [],
        "generation_seed": 42,
    }
    if world_request is not None:
        request.update(world_request)
    layout = _compile_chunk_plan(ChunkPlan.model_validate(plan), request)
    _normalize_terrain_seams(layout, request)
    _normalize_floor_support(layout)
    _normalize_space_headroom(layout)
    _normalize_passages(layout, request)
    _validate_layout_contract(layout, request)
    return WorldConfig.model_validate(_scene_document(layout, request)["world"])


def compile_room_furnishings(
    room: Any,
    furnishings: list[str | dict[str, Any] | PlannedFurnishing],
    *,
    coordinate_origin: tuple[float, float] = (0, 0),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile an upper room, subtracting its block origin for building-local XY."""
    space = LayoutSpace.model_validate(
        room.model_dump() if hasattr(room, "model_dump") else room
    )
    items = [
        PlannedFurnishing.model_validate(item) if isinstance(item, dict) else item
        for item in furnishings
    ]
    objects: list[LayoutObject] = []
    adjustments: list[dict[str, Any]] = []
    _compile_room_furnishings(
        space, items, f"{space.id}_", objects, adjustments, coordinate_origin
    )
    layout = GeneratedLayout(summary=space.id, spaces=[space], objects=objects)
    adjustments.extend(_normalize_floor_support(layout))
    document = _scene_document(
        layout, {"chunk": {"x": 0, "y": 0}}, include_opening_frames=False
    )
    return document["world"]["objects"], adjustments


def two_floor_blocks(building):
    building.update(
        size=[10, 10],
        height=3.2,
        door_side="west",
        connections="doors",
        furnishings=[],
        blocks=[
            {"room_type": "front_hall", "bounds_xy": [0, 0, 10, 3], "furnishings": []},
            {
                "room_type": "ground_room",
                "bounds_xy": [0, 3, 7.5, 10],
                "furnishings": ["table"],
            },
            {
                "room_type": "stairwell",
                "bounds_xy": [7.5, 3, 10, 10],
                "furnishings": [],
            },
        ],
    )


def upper_floor(result):
    doc = result["world"]
    ramp = next(s for s in doc["spaces"] if "stairwell_room" in s["id"])
    ground = next(s for s in doc["spaces"] if "ground_room_room" in s["id"])
    a, b, c, d = ramp["floor_polygon"]
    x0, y0 = a
    x1, y1 = c
    landing_y = y1 - 1.5
    z = ramp["floor_z"]
    top = z + 3.2
    prefix = f"c{result['request']['x']}_{result['request']['y']}"

    def opening(name, wall, offset, width, bottom):
        return {
            "id": prefix + name,
            "host_wall_index": wall,
            "offset_along_wall": offset,
            "width": width,
            "bottom_z": bottom,
            "top_z": bottom + 2.3,
        }

    ramp.update(
        kind="transition",
        floor_polygon=[[x0, y0], [x1, y0], [x1, landing_y], [x0, landing_y]],
        floor_z_vertices=[z, z, top, top],
        ceiling_z=top + 3.2,
        openings=[
            opening("_stairs_bottom", 0, 0.5, 1.5, z),
            opening("_stairs_top", 2, 0.5, 1.5, top),
        ],
    )

    ground["openings"] = [o for o in ground["openings"] if o["host_wall_index"] != 1]
    ground["openings"].append(
        opening("_ground_storage", 1, landing_y - y0 + 0.15, 1.2, z)
    )
    polygon = [[x0, landing_y], [x1, landing_y], [x1, y1], [x0, y1]]
    storage = {
        "id": prefix + "_under_landing",
        "kind": "indoor",
        "floor_polygon": polygon,
        "floor_z": z,
        "ceiling_z": top,
        "openings": [opening("_storage_ground", 3, 0.15, 1.2, z)],
    }
    landing = {
        "id": prefix + "_upper_landing",
        "kind": "indoor",
        "floor_polygon": polygon,
        "floor_z": top,
        "ceiling_z": top + 3.2,
        "openings": [
            opening("_landing_stairs", 0, 0.5, 1.5, top),
            opening("_landing_room", 3, 0.15, 1.2, top),
        ],
    }
    upper = {
        "id": prefix + "_upper_room",
        "kind": "indoor",
        "floor_polygon": deepcopy(ground["floor_polygon"]),
        "floor_z": top,
        "ceiling_z": top + 3.2,
        "openings": [opening("_room_landing", 1, landing_y - y0 + 0.15, 1.2, top)],
    }
    doc["spaces"].extend([storage, landing, upper])
    center = [sum(p[i] for p in upper["floor_polygon"]) / 4 for i in (0, 1)]
    doc["objects"].append(
        {
            "id": prefix + "_upper_table",
            "category": "reading_table",
            "center": [*center, top + 0.4],
            "extent_local": [2, 1, 0.8],
            "appearance": {"color": [164, 122, 77]},
            "relations": {
                "contained_in": upper["id"],
                "supported_by": upper["id"] + ".floor",
            },
        }
    )
    result["floors"] = 2
    result["plot_type"] = "two_storey"
    result["stairs"] = {
        "bottom": [(x0 + x1) / 2, y0, z],
        "top": [(x0 + x1) / 2, landing_y, top],
        "upper_room": upper["id"],
    }
    result["world"] = WorldConfig.model_validate(doc).model_dump(mode="json")
