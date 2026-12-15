"""Model-authored geometry layered onto the continuous, persisted geography."""

from copy import deepcopy
import math
from typing import Annotated
from pydantic import BaseModel, Field, model_validator
from .assets import CompositeAsset, Color
from app.schema.world import SpaceConfig
from app.geometry.room import floor_height_at
from .geography import clip, height, smooth, town_distance, river_distance, coast
from .opening import Landmark, surface

Number = Annotated[float, Field(ge=0, le=128)]


def compact_schema(schema, has_town=False):
    """Constrain serialization and positive dimensions, while keeping labels/geometry open."""
    schema = deepcopy(schema)
    properties = schema["properties"]
    definitions = schema["$defs"]

    def array(items):
        return {
            "type": "array",
            "prefixItems": items,
            "minItems": len(items),
            "maxItems": len(items),
        }

    color = array([{"type": "integer", "minimum": 0, "maximum": 255}] * 3)
    asset = deepcopy(definitions["DesignAsset"])
    asset["additionalProperties"] = False
    parts = asset["properties"]["parts"]["items"]["prefixItems"]
    for item in parts[3:]:
        item.update(exclusiveMinimum=0, maximum=12)
    id_schema = asset["properties"]["id"]
    label_schema = asset["properties"]["label"]
    size = array([{"type": "number", "exclusiveMinimum": 0, "maximum": 12}] * 3)
    parts = asset["properties"]["parts"]
    parts["minItems"] = 2
    parts["maxItems"] = 6
    shape = {"anyOf": [size, parts]}
    properties["assets"]["items"] = {
        "anyOf": [
            array([label_schema, color, shape]),
            array(
                [label_schema, color, shape, asset["properties"]["colors"]["anyOf"][0]]
            ),
        ]
    }
    properties["assets"]["minItems"] = 6
    properties["assets"]["maxItems"] = 10
    properties["motifs"]["minItems"] = 4 if has_town else 3
    properties["motifs"]["maxItems"] = 8 if has_town else 5
    building = definitions["PlannedBuilding"]
    if "furnishings" in building.get("required", []):
        building["required"].remove("furnishings")
    block = definitions["PlannedBuildingBlock"]
    building["properties"]["blocks"]["items"] = {
        "anyOf": [
            {"$ref": "#/$defs/PlannedBuildingBlock"},
            array([block["properties"]["room_type"], block["properties"]["bounds_xy"]]),
        ]
    }
    building_array = array(
        [
            building["properties"][key]
            for key in (
                "room_type",
                "position",
                "size",
                "height",
                "door_side",
                "blocks",
            )
        ]
    )
    facade = definitions["Facade"]["properties"]
    facade_array = array([facade[k] for k in ("wall", "floor")])
    references = {
        "type": "array",
        "items": {"type": "integer", "minimum": 0, "maximum": 9},
        "maxItems": 8,
    }
    motif = definitions["Motif"]["properties"]
    prefix = [motif[k] for k in ("id", "label", "description")] + [
        {**references, "maxItems": 6}
    ]
    building_spec = {"anyOf": [building_array, {"$ref": "#/$defs/PlannedBuilding"}]}
    facade_spec = {"anyOf": [facade_array, {"$ref": "#/$defs/Facade"}]}
    properties["motifs"]["items"] = {
        "anyOf": [
            array(prefix),
            array(prefix + [building_spec, motif["floors"]]),
            array(prefix + [building_spec, motif["floors"], facade_spec]),
        ]
    }
    if has_town:
        house = definitions["Motif"]
        house["properties"]["building"] = {"$ref": "#/$defs/PlannedBuilding"}
        house["properties"]["facade"] = {"$ref": "#/$defs/Facade"}
        house["properties"]["assets"] = {"type": "array", "maxItems": 0}
        house["required"] = [
            "id",
            "label",
            "description",
            "assets",
            "building",
            "floors",
            "facade",
        ]
        building["properties"]["blocks"]["items"] = {
            "$ref": "#/$defs/PlannedBuildingBlock"
        }
        properties["motifs"] = {
            "anyOf": [
                array([array(prefix)] * outdoor + [{"$ref": "#/$defs/Motif"}] * count)
                for outdoor in (2, 3, 4)
                for count in (2, 3, 4)
            ]
        }
    else:
        properties["motifs"]["items"] = array(prefix)
    for field, definition, keys in (
        ("layouts", "Layout", ("id", "label", "points", "jitter", "yaw")),
        ("zones", "Zone", ("label", "rect", "color")),
        ("hills", "Hill", ("center", "radius", "height")),
        ("routes", "Route", ("label", "points", "width", "color")),
        ("landscape", "Landscape", ("label", "rect", "assets", "density", "scale")),
    ):
        properties[field]["items"] = array(
            [definitions[definition]["properties"][key] for key in keys]
        )
    properties["landscape"]["items"]["prefixItems"][2] = {**references, "minItems": 1}
    properties["scatter_assets"] = {**references, "maxItems": 12}
    properties["landscape"]["minItems"] = 2
    properties["version"] = {"type": "integer", "const": 2}
    properties["layouts"]["minItems"] = 2
    schema["required"] = [
        "version",
        "title",
        "summary",
        "assets",
        "motifs",
        "layouts",
        "activity_sites",
        "landscape",
        "scatter_assets",
    ]
    schema["additionalProperties"] = False
    return schema


class DesignAsset(CompositeAsset):
    pass


class Landscape(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    rect: tuple[Number, Number, Number, Number]
    assets: list[str] = Field(min_length=1, max_length=8)
    density: float = Field(ge=0, le=16)
    scale: tuple[
        Annotated[float, Field(ge=0.5, le=1.5)], Annotated[float, Field(ge=0.5, le=1.5)]
    ] = (0.85, 1.15)

    @model_validator(mode="after")
    def ordered(self):
        a, b, c, d = self.rect
        if a >= c or b >= d:
            raise ValueError("landscape rect endpoints must increase")
        if self.scale[0] > self.scale[1]:
            raise ValueError("landscape scale range must increase")
        return self


class Layout(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")
    label: str = Field(min_length=1, max_length=40)
    points: list[
        tuple[
            Annotated[float, Field(ge=0, le=16)], Annotated[float, Field(ge=0, le=16)]
        ]
    ] = Field(min_length=2, max_length=8)
    jitter: float = Field(default=1, ge=0, le=4)
    yaw: float = Field(default=0, ge=-180, le=180)


class Zone(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    rect: tuple[Number, Number, Number, Number]
    color: Color

    @model_validator(mode="after")
    def ordered(self):
        if self.rect[0] >= self.rect[2] or self.rect[1] >= self.rect[3]:
            raise ValueError("zone rect endpoints must increase")
        return self


class Hill(BaseModel):
    center: tuple[Number, Number]
    radius: tuple[
        Annotated[float, Field(ge=16, le=48)], Annotated[float, Field(ge=16, le=48)]
    ]
    height: float = Field(ge=-4, le=12)


class Route(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    points: list[tuple[Number, Number]] = Field(min_length=2, max_length=5)
    width: float = Field(default=2, ge=1.5, le=4)
    color: Color = (184, 160, 111)

    @model_validator(mode="after")
    def segments(self):

        self.points = [
            tuple(min(128 - self.width / 2, max(self.width / 2, v)) for v in p)
            for p in self.points
        ]
        for a, b in zip(self.points, self.points[1:]):
            if a == b:
                raise ValueError("route segments must be nonzero")
        return self


class Facade(BaseModel):
    wall: Color = (168, 158, 140)
    floor: Color = (130, 111, 83)
    roof: Color = (97, 92, 87)
    window_width: float = Field(default=1.2, ge=0.5, le=2.5)
    window_height: float = Field(default=1.1, ge=0.5, le=1.5)


def polygon_bounds(poly):
    return [
        min(p[0] for p in poly),
        min(p[1] for p in poly),
        max(p[0] for p in poly),
        max(p[1] for p in poly),
    ]


def rect_polygon(rect):
    a, b, c, d = rect
    return [[a, b], [c, b], [c, d], [a, d]]


def clip_polygon(poly, boundary):
    for a, b in zip(boundary, boundary[1:] + boundary[:1]):
        poly = clip(
            poly, lambda x, y: (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        )
        if not poly:
            break
    return poly


def design_routes(region, cx, cy, opening=None):
    rx, ry = cx // 8, (cy + 4) // 8
    ox, oy = rx * 128, ry * 128 - 64
    roads = []
    reserved = (
        [
            rect_polygon(Landmark.model_validate(item).bounds())
            for item in opening.get("landmarks", [])
        ]
        if opening
        else []
    )
    for route in region.routes:
        segments = []
        for a, b in zip(route.points, route.points[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            nx, ny = -dy / length * route.width / 2, dx / length * route.width / 2
            polygon = [
                [ox + a[0] - nx, oy + a[1] - ny],
                [ox + b[0] - nx, oy + b[1] - ny],
                [ox + b[0] + nx, oy + b[1] + ny],
                [ox + a[0] + nx, oy + a[1] + ny],
            ]
            if any(clip_polygon(polygon, area) for area in reserved):
                break
            polygon = clip_polygon(
                polygon, rect_polygon([cx * 16, cy * 16, cx * 16 + 16, cy * 16 + 16])
            )
            if polygon:
                segments.append(
                    {
                        "id": f"design_path_{len(roads) + len(segments)}",
                        "kind": "footpath",
                        "bounds_xy": polygon_bounds(polygon),
                        "polygon": polygon,
                        "segment": [[ox + a[0], oy + a[1]], [ox + b[0], oy + b[1]]],
                        "width": route.width,
                        "color": route.color,
                    }
                )
        else:
            roads.extend(segments)
    return roads


def building_corridors(roads, cx, cy):
    """Existing room placement accepts rectangles; narrow strips approximate diagonal paths."""
    output = []
    for road in roads:
        if "polygon" not in road:
            output.append(road)
            continue
        a, b = road["segment"]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        n = math.ceil(length / 1.5)
        nx, ny = (
            abs(dy / length) * road["width"] / 2,
            abs(dx / length) * road["width"] / 2,
        )
        for i in range(n):
            p = [a[0] + dx * i / n, a[1] + dy * i / n]
            q = [a[0] + dx * (i + 1) / n, a[1] + dy * (i + 1) / n]
            rect = [
                max(cx * 16, min(p[0], q[0]) - nx),
                max(cy * 16, min(p[1], q[1]) - ny),
                min(cx * 16 + 16, max(p[0], q[0]) + nx),
                min(cy * 16 + 16, max(p[1], q[1]) + ny),
            ]
            if rect[0] < rect[2] and rect[1] < rect[3]:
                output.append(
                    {"id": road["id"] + f"_{i}", "kind": "footpath", "bounds_xy": rect}
                )
    return output


def designed_terrain(doc, roads, region, cx, cy, seed, opening=None):
    rx, ry = cx // 8, (cy + 4) // 8
    ox, oy = rx * 128, ry * 128 - 64
    zones = [
        (rect_polygon([ox + a, oy + b, ox + c, oy + d]), z.color)
        for z in region.zones
        for a, b, c, d in [z.rect]
    ]
    zones.extend((r["polygon"], r["color"]) for r in roads if "polygon" in r)
    zones.extend(
        (rect_polygon(r["bounds_xy"]), [174, 153, 107])
        for r in roads
        if "polygon" not in r
    )

    def elevation(x, y):
        bump = 0
        for hill in region.hills:
            r2 = sum(
                ((v - o - c) / r) ** 2
                for v, o, c, r in zip((x, y), (ox, oy), hill.center, hill.radius)
            )
            bump += hill.height * max(0, 1 - r2) ** 2
        edge = smooth(min(x - ox - 8, ox + 120 - x, y - oy - 8, oy + 120 - y) / 16)
        if opening is not None:
            margin = min(
                (
                    max(a - x, x - c, b - y, y - d, 0)
                    for a, b, c, d in opening["building_areas"]
                ),
                default=16,
            )
            return (
                0
                if surface(opening, x, y)["water"]
                else bump * edge * smooth(margin / 16)
            )
        return (
            bump
            * edge
            * smooth((town_distance(x, y) - 48) / 16)
            * smooth(river_distance(x, y, seed) / 16)
            * smooth((coast(y, seed) - x) / 16)
        )

    output = []
    replacements = {}
    for raw in doc["spaces"]:
        if raw["kind"] != "outdoor":
            output.append(raw)
            continue
        base = SpaceConfig.model_validate(raw)
        z = [
            (
                raw.get("floor_z_vertices")
                or [raw["floor_z"]] * len(raw["floor_polygon"])
            )[i]
            + elevation(*p)
            for i, p in enumerate(raw["floor_polygon"])
        ]
        space = base.model_copy(
            update={"floor_z": min(z), "floor_z_vertices": z, "ceiling_z": max(z) + 24}
        )
        polys = [raw["floor_polygon"]]
        replacements[raw["id"]] = []
        active = [
            (poly, color)
            for poly, color in zones
            if clip_polygon(raw["floor_polygon"], poly)
        ]
        for boundary, _ in active:
            for a, b in zip(boundary, boundary[1:] + boundary[:1]):

                def side(x, y):
                    return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])

                divided = []
                for poly in polys:
                    if (
                        min(side(*p) for p in poly) < -1e-8
                        and max(side(*p) for p in poly) > 1e-8
                    ):
                        divided.extend(
                            part
                            for part in (
                                clip(poly, side),
                                clip(poly, lambda x, y: -side(x, y)),
                            )
                            if part
                        )
                    else:
                        divided.append(poly)
                polys = divided
        for poly in polys:
            x = sum(p[0] for p in poly) / len(poly)
            y = sum(p[1] for p in poly) / len(poly)
            color = raw.get("floor_color")
            color = next(
                (
                    c
                    for boundary, c in reversed(active)
                    if all(
                        (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= -1e-8
                        for a, b in zip(boundary, boundary[1:] + boundary[:1])
                    )
                ),
                color,
            )
            z = [floor_height_at(space, p) for p in poly]
            output.append(
                {
                    **raw,
                    "id": f"g{cx}_{cy}_design_{len(output)}",
                    "floor_polygon": poly,
                    "floor_z": min(z),
                    "floor_z_vertices": z,
                    "floor_color": color,
                    "ceiling_z": max(z) + 24,
                }
            )
            replacements[raw["id"]].append(output[-1])

    for road in roads:
        if not road["id"].startswith("design_path_"):
            continue
        a, b, c, d = road["bounds_xy"]
        a, b, c, d = (
            max(a, cx * 16),
            max(b, cy * 16),
            min(c, cx * 16 + 16),
            min(d, cy * 16 + 16),
        )
        if a >= c or b >= d:
            continue
        uncovered = [road["polygon"]]
        for floor in doc["spaces"]:
            if floor["kind"] != "outdoor":
                continue
            boundary = floor["floor_polygon"]
            outside = []
            orientation = (
                1
                if sum(
                    p[0] * q[1] - q[0] * p[1]
                    for p, q in zip(boundary, boundary[1:] + boundary[:1])
                )
                > 0
                else -1
            )
            for poly in uncovered:
                inside = poly
                for p, q in zip(boundary, boundary[1:] + boundary[:1]):
                    if not inside:
                        break

                    def side(x, y):
                        return orientation * (
                            (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])
                        )

                    piece = clip(inside, lambda x, y: -side(x, y))
                    if piece:
                        outside.append(piece)
                    inside = clip(inside, side)
            uncovered = outside
            if not uncovered:
                break
        for poly in uncovered:
            z = [
                (0.35 if opening is not None else height(x, y, seed)) + elevation(x, y)
                for x, y in poly
            ]
            output.append(
                {
                    "id": f"g{cx}_{cy}_design_bridge_{len(output)}",
                    "kind": "outdoor",
                    "floor_polygon": poly,
                    "floor_z": min(z),
                    "floor_z_vertices": z,
                    "floor_color": road["color"],
                    "ceiling_z": max(z) + 24,
                    "openings": [],
                }
            )
    doc["spaces"] = output
    for obj in doc["objects"]:
        relations = obj.get("relations", {})
        old = relations.get("contained_in")
        if old not in replacements:
            continue
        candidates = replacements[old]
        chosen = next(
            (
                s
                for s in candidates
                if floor_height_at(SpaceConfig.model_validate(s), obj["center"][:2])
                is not None
            ),
            candidates[0],
        )
        relations["contained_in"] = chosen["id"]
        if relations.get("supported_by") == old + ".floor":
            relations["supported_by"] = chosen["id"] + ".floor"
    return doc, roads


def stair_contacts(ground, height_m):
    from .compiler import _shared_edge_overlap

    stair = next((s for s in ground if "_stairwell_room" in s["id"]), None)
    if stair is None:
        raise ValueError("two floors need a stairwell block")
    contacts = []
    for room in ground:
        if room is stair:
            continue
        shared = _shared_edge_overlap(
            SpaceConfig.model_validate(stair), SpaceConfig.model_validate(room)
        )
        if shared:
            contacts.append((room, *shared))
    pair = next(
        (
            (a, b)
            for a in contacts
            for b in contacts
            if (a[1] + 2) % 4 == b[1]
            and math.dist(a[3], a[4]) >= 1.2
            and math.dist(b[3], b[4]) >= 1.2
        ),
        None,
    )
    if pair is None:
        raise ValueError("stairwell needs rooms adjoining opposite ends")
    bottom, top = pair
    polygon = stair["floor_polygon"]
    axis = 1 if bottom[1] in (0, 2) else 0
    if max(p[axis] for p in polygon) - min(p[axis] for p in polygon) < height_m / 0.75:
        raise ValueError("stairwell too short for a walkable ramp")
    if max(p[1 - axis] for p in polygon) - min(p[1 - axis] for p in polygon) < 1.8:
        raise ValueError("stairwell needs at least 1.8m width")
    return stair, bottom, top, contacts, axis


def validate_stairs(building):
    from .compiler import _shared_edge_overlap

    ground = []
    for i, block in enumerate(building.blocks):
        a, b, c, d = block.bounds_xy
        ground.append(
            {
                "id": f"check_{block.room_type}_room_{i}",
                "kind": "indoor",
                "floor_polygon": [[a, b], [c, b], [c, d], [a, d]],
                "floor_z": 0,
                "ceiling_z": building.height,
                "openings": [],
            }
        )
    stair_contacts(ground, building.height)
    rooms = [
        SpaceConfig.model_validate(s)
        for s in ground
        if "_stairwell_room" not in s["id"]
    ]
    reached = {0}
    while True:
        expanded = reached | {
            j
            for i in reached
            for j, room in enumerate(rooms)
            if _shared_edge_overlap(rooms[i], room)
        }
        if expanded == reached:
            break
        reached = expanded
    if len(reached) != len(rooms):
        raise ValueError(
            "rooms excluding the stairwell must also connect, so both floors remain accessible"
        )


def custom_upper_floor(doc, height_m, building=None):
    """Use the model's rooms and staircase footprint, never replace the building plan."""
    ground = [s for s in doc["spaces"] if s["kind"] == "indoor"]
    stair, bottom, top, contacts, axis = stair_contacts(ground, height_m)
    polygon = stair["floor_polygon"]
    z = stair["floor_z"]
    upper = []
    for room in ground:
        if room is stair:
            continue
        copy = deepcopy(room)
        copy.update(
            id=room["id"] + "_upper", floor_z=z + height_m, ceiling_z=z + 2 * height_m
        )
        for opening in copy["openings"]:
            opening["id"] += "_upper"
            opening["bottom_z"] += height_m
            opening["top_z"] += height_m

        copy["openings"] = [
            o for o in copy["openings"] if "building_door" not in o["id"]
        ]
        upper.append(copy)
    from .compiler import _opening_world_segment

    for room, stair_wall, room_wall, start, end in contacts:
        for target in (
            room,
            next(s for s in upper if s["id"] == room["id"] + "_upper"),
        ):
            keep = []
            for opening in target["openings"]:
                if opening["host_wall_index"] != room_wall:
                    keep.append(opening)
                    continue
                config = SpaceConfig.model_validate(target)
                left, right = _opening_world_segment(
                    config, next(o for o in config.openings if o.id == opening["id"])
                )
                direction = 0 if abs(end[0] - start[0]) > abs(end[1] - start[1]) else 1
                if (
                    min(
                        max(left[direction], right[direction]),
                        max(start[direction], end[direction]),
                    )
                    <= max(
                        min(left[direction], right[direction]),
                        min(start[direction], end[direction]),
                    )
                    + 1e-6
                ):
                    keep.append(opening)
            target["openings"] = keep
    stair.update(kind="transition", ceiling_z=z + 2 * height_m, openings=[])
    baseline = polygon[bottom[1]][axis]
    stair["floor_z_vertices"] = [
        z if abs(p[axis] - baseline) < 1e-6 else z + height_m for p in polygon
    ]
    for contact, level, target in (
        (bottom, z, bottom[0]),
        (
            top,
            z + height_m,
            next(s for s in upper if s["id"] == top[0]["id"] + "_upper"),
        ),
    ):
        room, sw, rw, start, end = contact
        length = math.dist(start, end)
        width = min(1.5, length)
        mid = [(a + b) / 2 for a, b in zip(start, end)]
        for space, wall in ((stair, sw), (target, rw)):
            offset = math.dist(space["floor_polygon"][wall], mid) - width / 2
            space["openings"].append(
                {
                    "id": space["id"] + f"_stair_{level}",
                    "host_wall_index": wall,
                    "offset_along_wall": max(0, offset),
                    "width": width,
                    "bottom_z": level,
                    "top_z": level + min(2.2, height_m),
                }
            )
    doc["spaces"].extend(upper)
    if building is not None:
        from .compiler import compile_room_furnishings

        for index, room in enumerate(ground):
            if room is stair:
                continue
            block = building["blocks"][index]
            furnishings = block.get("upper_furnishings")
            if furnishings is None:
                furnishings = block.get("furnishings", [])
            target = next(
                space for space in upper if space["id"] == room["id"] + "_upper"
            )
            origin = (
                tuple(block["bounds_xy"][:2])
                if building.get("furnishing_coordinates") == "building"
                else (0, 0)
            )
            objects, _ = compile_room_furnishings(
                target, furnishings, coordinate_origin=origin
            )
            doc["objects"].extend(objects)


def decorate_building(doc, facade, *, add_windows=True):
    if facade is None:
        return
    from .compiler import _shared_edge_overlap

    rooms = [s for s in doc["spaces"] if s["kind"] != "outdoor"]
    for room in rooms:
        for key, value in (
            ("wall_color", facade.wall),
            ("floor_color", facade.floor),
            ("ceiling_color", facade.roof),
        ):
            if room.get(key) is None:
                room[key] = value
        if room["kind"] == "transition" or not add_windows:
            continue
        for wall, (a, b) in enumerate(
            zip(
                room["floor_polygon"],
                room["floor_polygon"][1:] + room["floor_polygon"][:1],
            )
        ):
            adjacent = False
            for other in rooms:
                if other is room or abs(other["floor_z"] - room["floor_z"]) > 0.1:
                    continue
                shared = _shared_edge_overlap(
                    SpaceConfig.model_validate(room), SpaceConfig.model_validate(other)
                )
                if shared and shared[0] == wall:
                    adjacent = True
                    break
            if adjacent:
                continue
            if any(o["host_wall_index"] == wall for o in room["openings"]):
                continue
            length = math.dist(a, b)
            width = min(facade.window_width, length - 0.6)
            if width < 0.5:
                continue
            room["openings"].append(
                {
                    "id": room["id"] + f"_window_{wall}",
                    "host_wall_index": wall,
                    "offset_along_wall": (length - width) / 2,
                    "width": width,
                    "bottom_z": room["floor_z"] + 1,
                    "top_z": min(
                        room["floor_z"] + 1 + facade.window_height,
                        room["ceiling_z"] - 0.2,
                    ),
                }
            )
