from itertools import pairwise
from math import cos, dist, radians, sin
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Area(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    label: str = Field(min_length=1, max_length=60)
    bounds_xy: tuple[float, float, float, float]
    color: tuple[int, int, int]
    water: bool = False

    @model_validator(mode="after")
    def geometry(self):
        a, b, c, d = self.bounds_xy
        if a >= c or b >= d or not all(0 <= n <= 384 for n in (a, b, c, d)):
            raise ValueError("Area bounds must be ordered within [0, 384]")
        if any(not 0 <= n <= 255 for n in self.color):
            raise ValueError("Area color must be RGB in [0,255]")
        return self


class Landmark(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    label: str = Field(min_length=1, max_length=40)
    ahead_m: float = Field(ge=2, le=384)
    side_m: float = Field(ge=-36, le=36)
    center_xy: tuple[float, float] | None = None
    size: tuple[float, float, float]
    color: tuple[int, int, int]
    yaw: float = Field(default=0, ge=-180, le=180)
    support: Literal["land", "water"] = "land"

    def bounds(self):
        x, y = self.center_xy
        width, depth, _ = self.size
        angle = radians(self.yaw)
        a = (abs(cos(angle)) * width + abs(sin(angle)) * depth) / 2 + 0.25
        b = (abs(sin(angle)) * width + abs(cos(angle)) * depth) / 2 + 0.25
        return x - a, y - b, x + a, y + b


class Opening(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    brief: str = Field(min_length=1, max_length=480)
    first_view: list[str] = Field(min_length=1, max_length=8)
    landmarks: list[Landmark] = Field(default_factory=list, max_length=8)
    ground: Area
    areas: list[Area] = Field(default_factory=list, max_length=12)
    building_areas: list[tuple[float, float, float, float]] = Field(
        default_factory=list, max_length=8
    )
    waypoints_xy_m: list[tuple[float, float]] = Field(min_length=2, max_length=12)
    path_width: float = Field(ge=1.5, le=6)
    path_color: tuple[int, int, int]

    @model_validator(mode="after")
    def geometry(self):
        if self.ground.water or self.ground.bounds_xy != (0, 0, 384, 384):
            raise ValueError(
                "The default ground must be non-water with bounds [0,0,384,384]"
            )
        if any(
            not (0 <= a < c <= 384 and 0 <= b < d <= 384)
            for a, b, c, d in self.building_areas
        ):
            raise ValueError("Building areas must be ordered within [0, 384]")
        if any(not 0 <= n <= 255 for n in self.path_color):
            raise ValueError("Path color must be RGB in [0,255]")
        if any(not 8 <= v <= 376 for p in self.waypoints_xy_m for v in p):
            raise ValueError("Waypoints must stay within [8, 376]")
        for a, b in pairwise(self.waypoints_xy_m):
            length = dist(a, b)
            if length < 1:
                raise ValueError("Route segments must be at least one metre")
            for i in range(int(length) + 2):
                t = i / (int(length) + 1)
                x, y = (v + (w - v) * t for v, w in zip(a, b))
                if any(
                    area.water and contains(area.bounds_xy, x, y, self.path_width / 2)
                    for area in self.areas
                ):
                    raise ValueError(
                        "Walking path and its clearance must stay off water"
                    )
        placed = []
        if self.landmarks and all(item.ahead_m > 30 for item in self.landmarks):
            raise ValueError(
                "At least one theme-defining opening landmark must be in the first 30 m"
            )
        for item in self.landmarks:
            depth, lateral = item.ahead_m, item.side_m
            if depth <= 30 and abs(lateral) > depth:
                raise ValueError(f"{item.label}: abs(side_m) must not exceed ahead_m")
            point, forward = route_position(self.waypoints_xy_m, depth)
            item.center_xy = (
                point[0] + forward[1] * lateral,
                point[1] - forward[0] * lateral,
            )
            sx, sy, sz = item.size
            if not (0.2 <= sx <= 128 and 0.2 <= sy <= 128 and 0.10 <= sz <= 12) or any(
                not 0 <= c <= 255 for c in item.color
            ):
                raise ValueError(
                    f"{item.label}: use physical dimensions up to 128 m horizontally and 12 m high, and valid RGB"
                )
            a, b, c, d = bounds = item.bounds()
            if not (0 <= a < c <= 384 and 0 <= b < d <= 384):
                raise ValueError(
                    f"{item.label}: the whole opening object must fit inside the world bounds"
                )
            if any(overlap(bounds, r) for r in placed):
                raise ValueError(f"{item.label}: opening landmarks must not overlap")
            water = [
                area.bounds_xy
                for area in self.areas
                if area.water and overlap(bounds, area.bounds_xy)
            ]
            if item.support == "land" and water:
                raise ValueError(f"{item.label}: put land objects outside water")
            if item.support == "water" and not any(
                x0 <= a < c <= x1 and y0 <= b < d <= y1 for x0, y0, x1, y1 in water
            ):
                zones = [area.bounds_xy for area in self.areas if area.water]
                raise ValueError(
                    f"{item.label}: calculated bounds {tuple(round(v, 1) for v in bounds)} are outside water {zones}; change ahead_m, side_m, or water bounds"
                )
            if any(
                segment_hits(
                    a0,
                    b0,
                    (
                        a - self.path_width / 2,
                        b - self.path_width / 2,
                        c + self.path_width / 2,
                        d + self.path_width / 2,
                    ),
                )
                for a0, b0 in pairwise(self.waypoints_xy_m)
            ):
                raise ValueError(
                    f"{item.label}: keep the walking corridor clear of the opening landmark"
                )
            placed.append(bounds)
        return self


def contains(bounds, x, y, margin=0):
    a, b, c, d = bounds
    return a - margin <= x < c + margin and b - margin <= y < d + margin


def overlap(a, b):
    return all(max(a[i], b[i]) < min(a[i + 2], b[i + 2]) for i in range(2))


def segment_hits(a, b, bounds):
    entry, exit = 0.0, 1.0
    for axis, (x, y) in enumerate(zip(a, b)):
        low, high = bounds[axis], bounds[axis + 2]
        if x == y:
            if not low < x < high:
                return False
            continue
        begin, end = sorted(((low - x) / (y - x), (high - x) / (y - x)))
        entry, exit = max(entry, begin), min(exit, end)
    return entry < exit


def route_position(points, distance):
    for a, b in pairwise(points):
        length = dist(a, b)
        if distance <= length:
            forward = tuple((v - u) / length for u, v in zip(a, b))
            return tuple(u + distance * f for u, f in zip(a, forward)), forward
        distance -= length
    raise ValueError(
        "An object must use an ahead_m within the total walking route length"
    )


def plan_opening(planner, scene, seed):
    length = scene["route"]["distance_m"]
    state = {
        "prompt": scene["world_prompt"],
        "seed": seed,
        "target_walk_length_m": length,
        "accepted_walk_length_m": [round(0.9 * length, 1), round(1.1 * length, 1)],
    }
    instructions = """Design the opening from the user's prompt. Choose the terrain, setting, route and spawn.
The first waypoint is the spawn; the second sets the initial direction. Show the main subjects, concrete facilities and
spatial relationships in the first view and within the first 30 metres. For theme transitions, start in the first theme
and walk into the second. Use world coordinates X/Y 0–384 m. Set ground bounds_xy to [0,0,384,384] and choose its
purpose and color. Ordered areas can override the ground, including water. Put building_areas only on land, reserving
at least one full 16 m chunk per building. Describe the layout in brief and name what should be visible in first_view.
The whole route and its width must be on land, and its length must fall in accepted_walk_length_m.
Choose path_width and path_color for the setting.
Describe landmarks with label, ahead_m (cumulative route distance), side_m (negative on the left, positive on the right),
size (full width, depth, height in metres), color, optional yaw, and support (land or water). Omit center_xy.
Put main opening landmarks within 30 m and transition landmarks in the corresponding later segment.
Use realistic lengths, including above 12 m for linear features. Keep footprints separate, in bounds and off the path.
Floating landmarks must fit wholly inside a water area. Facing east, left is +Y and right is -Y.
Facing north, left is -X and right is +X. If walking along a shore, keep the path centre within 8 m of the
near shoreline and the entire path on land. For example, a path heading east at Y=100 with a right shoreline at Y=94
places a landmark at Y=90 when side_m=10. Choose the actual direction and coordinates yourself."""
    for attempt in range(4):
        repair = ""
        if attempt:
            error = state["validation_error"]
            repair = (
                "\nThe previous plan was invalid. "
                + error
                + " Return a complete corrected plan."
            )
            if "water" in error:
                repair += "Check the path-to-shore distance before choosing side_m and size. If water is too far away, change the path or shoreline."
        result = planner.ask(
            "live_region_opening",
            instructions + repair,
            state,
            max_new_tokens=2400,
            conversation_id=f"world/{scene['id']}",
            output_schema=Opening.model_json_schema(),
        )
        try:
            opening = Opening.model_validate(result)
            distance = sum(dist(a, b) for a, b in pairwise(opening.waypoints_xy_m))
            if not 0.9 * length <= distance <= 1.1 * length:
                raise ValueError(f"Route length {distance:.1f} must be near {length} m")
            return opening.model_dump(mode="json")
        except ValueError as exc:
            if attempt == 3:
                raise
            state.update(
                previous_plan=result, validation_error=str(exc).split(" [type=")[0]
            )


def surface(opening, x, y):
    return next(
        (
            area
            for area in reversed(opening["areas"])
            if contains(area["bounds_xy"], x, y)
        ),
        opening["ground"],
    )


def building_allowed(opening, cx, cy):
    x, y = cx * 16, cy * 16
    fits = any(
        a <= x and b <= y and x + 16 <= c and y + 16 <= d
        for a, b, c, d in opening["building_areas"]
    )
    return fits and not any(
        area["water"] and max(x, a) < min(x + 16, c) and max(y, b) < min(y + 16, d)
        for area in opening["areas"]
        for a, b, c, d in (area["bounds_xy"],)
    )


def template_scale(item):
    return max(1.0, max(item["size"][:2]) / 11.99)


def landmarks(opening):
    for i, item in enumerate(opening.get("landmarks", [])):
        x, y = item["center_xy"]
        scale = template_scale(item)
        sx, sy, sz = (v / scale for v in item["size"])
        asset = {
            "id": f"opening_asset_{i}",
            "label": item["label"],
            "color": item["color"],
            "parts": [[0, 0, sz / 2, sx, sy, sz]],
        }
        yield (int(x // 16), int(y // 16)), asset, item


def terrain(opening, cx, cy, camera):
    from .design import clip_polygon, polygon_bounds, rect_polygon

    prefix = f"g{cx}_{cy}"
    left, bottom = cx * 16, cy * 16
    bounds = [left, bottom, left + 16, bottom + 16]
    doc = {
        "id": prefix,
        "coordinate_system": {"handedness": "right", "up_axis": "z", "unit": "meter"},
        "camera_start": camera,
        "spaces": [],
        "objects": [],
    }
    splits = [{edge, edge + 8, edge + 16} for edge in (left, bottom)]
    for area in opening["areas"]:
        for axis, cuts in enumerate(splits):
            cuts.update(
                v
                for v in area["bounds_xy"][axis::2]
                if bounds[axis] < v < bounds[axis + 2]
            )
    for x0, x1 in pairwise(sorted(splits[0])):
        for y0, y1 in pairwise(sorted(splits[1])):
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            area = surface(opening, x, y)
            if area["water"]:
                doc["objects"].append(
                    {
                        "id": f"{prefix}_water_{len(doc['objects'])}",
                        "category": "river_surface",
                        "center": [x, y, -0.08],
                        "extent_local": [x1 - x0, y1 - y0, 0.10],
                        "appearance": {"color": area["color"]},
                    }
                )
            else:
                doc["spaces"].append(
                    {
                        "id": f"{prefix}_ground_{len(doc['spaces'])}",
                        "kind": "outdoor",
                        "floor_polygon": rect_polygon([x0, y0, x1, y1]),
                        "floor_z": 0.35,
                        "floor_color": area["color"],
                        "ceiling_z": 24.35,
                    }
                )
    roads = []
    for index, (a, b) in enumerate(pairwise(opening["waypoints_xy_m"])):
        scale = opening["path_width"] / (2 * dist(a, b))
        nx, ny = scale * (a[1] - b[1]), scale * (b[0] - a[0])
        poly = [
            [a[0] - nx, a[1] - ny],
            [b[0] - nx, b[1] - ny],
            [b[0] + nx, b[1] + ny],
            [a[0] + nx, a[1] + ny],
        ]
        poly = clip_polygon(poly, rect_polygon(bounds))
        if poly:
            roads.append(
                {
                    "id": f"opening_path_{index}",
                    "kind": "footpath",
                    "bounds_xy": polygon_bounds(poly),
                    "polygon": poly,
                    "segment": [a, b],
                    "width": opening["path_width"],
                    "color": opening["path_color"],
                }
            )
    return doc, roads
