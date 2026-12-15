from copy import deepcopy
import hashlib

from collections import Counter
import json
import math
import random
import time
from typing import Literal
from pydantic import BaseModel, Field, model_validator
from . import opening as prompt_opening
from .geography import terrain, biome, height, river_distance, coast, town_distance
from .geometry import write_json as save
from .compiler import compile_plan, PlannedBuilding
from .assets import Asset, coarse_world
from .design import (
    DesignAsset,
    Layout,
    Zone,
    Hill,
    Route,
    Facade,
    Landscape,
    design_routes,
    designed_terrain,
    custom_upper_floor,
    decorate_building,
    validate_stairs,
    compact_schema,
    building_corridors,
    clip_polygon,
    rect_polygon,
)
from app.schema.world import WorldConfig, SpaceConfig
from app.geometry.room import floor_height_at


def region_key(x, y):
    return x // 8, (y + 4) // 8


class Motif(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")
    label: str = Field(min_length=1, max_length=40)
    description: str = Field(min_length=1, max_length=120)
    assets: list[str] = Field(default_factory=list, max_length=6)
    building: PlannedBuilding | None = None
    floors: Literal[1, 2] = 1
    facade: Facade | None = None
    layout_usage: Literal["residential", "lodging", "workshop", "open"] | None = None


class Region(BaseModel):
    version: Literal[1, 2] = 1
    title: str = Field(min_length=1, max_length=40)
    summary: str = Field(min_length=1, max_length=160)
    assets: list[DesignAsset] = Field(min_length=3, max_length=12)
    motifs: list[Motif] = Field(min_length=3, max_length=8)
    layouts: list[Layout] = Field(default_factory=list, max_length=3)
    zones: list[Zone] = Field(default_factory=list, max_length=3)
    hills: list[Hill] = Field(default_factory=list, max_length=2)
    routes: list[Route] = Field(default_factory=list, max_length=2)
    activity_sites: dict[str, list[tuple[float, float]]] = Field(default_factory=dict)
    landscape: list[Landscape] = Field(default_factory=list, max_length=6)
    scatter_assets: list[str] | None = Field(default=None, max_length=12)

    @model_validator(mode="after")
    def references(self):
        ids = {a.id for a in self.assets}
        if any(not set(p.assets) <= ids for p in self.landscape):
            raise ValueError("unknown landscape asset reference")
        if self.scatter_assets is not None:
            scatter = set(self.scatter_assets)
            if not scatter <= ids:
                raise ValueError("unknown scatter asset reference")
            if any(not set(p.assets) <= scatter for p in self.landscape):
                raise ValueError(
                    "landscape may only reference scatter_assets; place facilities and boundaries at purposeful activity_sites"
                )
            for m in self.motifs:
                if set(m.assets) - scatter and m.id not in self.activity_sites:
                    raise ValueError(
                        f"{m.id}: non-scatter assets need explicit activity_sites, not per-chunk random copies"
                    )
        if not set(self.activity_sites) <= {m.id for m in self.motifs}:
            raise ValueError("unknown activity motif")
        if any(
            len(points) > 6
            or any(not 0 <= x < 128 or not 0 <= y < 128 for x, y in points)
            for points in self.activity_sites.values()
        ):
            raise ValueError("activity sites need at most six points inside region")
        if len(ids) != len(self.assets) or len({m.id for m in self.motifs}) != len(
            self.motifs
        ):
            raise ValueError("IDs must be unique")
        if sum(m.building is None for m in self.motifs) < 2:
            raise ValueError("need at least two outdoor-only alternatives")
        for m in self.motifs:
            if not set(m.assets) <= ids:
                raise ValueError("unknown asset reference")
            if self.version == 2 and m.building and m.floors == 2:
                try:
                    validate_stairs(m.building)
                except ValueError as exc:
                    raise ValueError(
                        f"{m.id}: {exc}; stairwell length must be >= {m.building.height / 0.75:.2f}m, with rooms at both long-axis ends, or choose one floor"
                    ) from exc
        if len({v.id for v in self.layouts}) != len(self.layouts):
            raise ValueError("layout IDs must be unique")
        if self.version == 2 and not self.layouts:
            raise ValueError("new region needs model-designed layouts")
        radius = 6 if self.version == 2 else 1.8
        for a in self.assets:
            if any(
                abs(x) + sx / 2 > radius or abs(y) + sy / 2 > radius
                for x, y, z, sx, sy, sz in a.parts
            ):
                raise ValueError(
                    f"{a.id}: XY part extent exceeds +-{radius}m; check center.y is horizontal not height"
                )
        return self


PROMPT = """Design the current 128 m region. Choose open-ended names, purposes and outdoor layouts. Use fixed interior
floor plans for buildings; furnishings are planned separately. Preserve continuous roads, rivers and coastlines
at region boundaries. Return compact JSON, version 2, with a title of at most 40 characters and a summary of at most 160. Create foreground, middle
distance and height variation. Change the geometry and layout to fit the terrain and neighbouring regions.

activity_sites maps motif IDs to 1–3 locations [x,y] in region-local coordinates, 0–128 m. Place purposeful
facilities near paths or activity spaces. Place natural objects through landscape. Put each building at one unique
site near town_plots, with at least 6 m between building outlines. Leave space for yards and public areas.
assets defines 6–10 objects. Use a single complete box for each ordinary object. Use [label,[R,G,B],[w,d,h]]
or, for trees only, [label,[R,G,B],[[x,y,z,w,d,h],...]] with 2–6 connected parts and optional per-part colors.
Every tree part must connect to a grounded trunk. z is centre height. Positive dimensions, XY within ±6 m,
height at most 12 m. For common natural objects, width and depth are usually 0.5–3 m.
scatter_assets lists objects suited to random placement and orientation, typically natural objects.
Fences, railings, curbs and boundary hedges belong at purposeful activity_sites with layout-controlled orientation.
landscape defines 2–6 continuous patches [label,[x0,y0,x1,y1],asset_indices,density,[min_scale,max_scale]].
Coordinates 0–128 m. Reference scatter_assets only. Mix overlapping patches at their respective densities.
Density 0–16 is expected objects per 256 square metres, scale 0.5–1.5. Cover most usable land while varying
density, height and scale. Roads, water and interiors are excluded automatically. Use density 0 for clearings.
motifs contains 3–5 outdoor proposals or 4–8 town proposals, including 2–4 outdoor proposals and 2–4 unique
buildings when space permits. Use [id,label,activity,asset_indices] with zero-based indices. Buildings can omit
extra assets and add building, floors and facade fields. vary the building size, proportions, height and color.
Building format: [purpose,corner,[width,depth],height,door_side,blocks]. Use northwest/northeast/southwest/
southeast, door side north/south/east/west, width and depth 3–12 m, storey height 2.6–4.5 m. New buildings
use floors:1 and one block [whole-building purpose,[0,0,width,depth]]. The fixed design places interior walls,
doors and windows. Preserve valid rooms and stairs in existing two-storey plans. facade is [wall color,
floor color,ceiling color,roof color]. Use layout_usage residential/lodging/workshop/open for every building.
Layout format: define two layouts [id,label,[[x,y],...],jitter,yaw], with 2–4 anchors at 2–14 m within the
chunk, jitter 0–4 m, yaw −180–180. These are options for the local planner.
zones are [label,[x0,y0,x1,y1],[R,G,B]] in increasing region coordinates, with later ground colors taking
precedence. Keep the main route. hills are [[x,y],[rx,ry],height], radius 16–48 m and height −4–12 m.
Hills fade near borders, waterways and towns. routes are [label,[[x,y],...],width,[R,G,B]], 2–4 points
within 3–125 m and width 1.5–4 m. Connect existing routes and activity sites when practical. Use at least two
types of spatial features, up to three zones, two hills and two side routes. Do not duplicate paths or use zero dimensions."""


def expand_region(raw):
    """Expand compact model output; saved regions keep the existing public schema."""
    data = deepcopy(raw)
    for index, asset in enumerate(data.get("assets", [])):
        if isinstance(asset, list):
            if isinstance(asset[1], list):
                asset = {
                    "id": f"a{index}",
                    **dict(
                        zip(
                            ("label", "color", "shape", "colors")[: len(asset)],
                            asset,
                            strict=True,
                        )
                    ),
                }
            else:
                asset = dict(
                    zip(
                        ("id", "label", "color", "shape", "colors")[: len(asset)],
                        asset,
                        strict=True,
                    )
                )
            shape = asset.pop("shape")
            asset["parts" if isinstance(shape[0], list) else "size"] = shape
            data["assets"][index] = asset
    for index, motif in enumerate(data.get("motifs", [])):
        if isinstance(motif, list):
            if not 4 <= len(motif) <= 7:
                raise ValueError("motif needs 4 to 7 entries")
            data["motifs"][index] = dict(
                zip(
                    (
                        "id",
                        "label",
                        "description",
                        "assets",
                        "building",
                        "floors",
                        "facade",
                    )[: len(motif)],
                    motif,
                    strict=True,
                )
            )
        building = data["motifs"][index].get("building")
        if isinstance(building, list):
            building = dict(
                zip(
                    ("room_type", "position", "size", "height", "door_side", "blocks"),
                    building,
                    strict=True,
                )
            )
            data["motifs"][index]["building"] = building
        if isinstance(building, dict):
            building.setdefault("furnishings", [])
            building["blocks"] = [
                dict(zip(("room_type", "bounds_xy"), block, strict=True))
                if isinstance(block, list)
                else block
                for block in building.get("blocks", [])
            ]
            if data.get("version", 1) == 2 and building["blocks"]:
                ox = min(b["bounds_xy"][0] for b in building["blocks"])
                oy = min(b["bounds_xy"][1] for b in building["blocks"])
                for block in building["blocks"]:
                    a, b, c, d = block["bounds_xy"]
                    block["bounds_xy"] = [a - ox, b - oy, c - ox, d - oy]
        facade = data["motifs"][index].get("facade")
        if isinstance(facade, list):
            data["motifs"][index]["facade"] = dict(
                zip(
                    ("wall", "floor", "roof", "roof_profile")[: len(facade)],
                    facade,
                    strict=True,
                )
            )
        references = data["motifs"][index].get("assets", [])
        data["motifs"][index]["assets"] = [
            data["assets"][item]["id"]
            if isinstance(item, int) and 0 <= item < len(data["assets"])
            else item
            for item in references
        ]
    for field, keys in (
        ("layouts", ("id", "label", "points", "jitter", "yaw")),
        ("zones", ("label", "rect", "color")),
        ("hills", ("center", "radius", "height")),
        ("routes", ("label", "points", "width", "color")),
        ("landscape", ("label", "rect", "assets", "density", "scale")),
    ):
        data[field] = [
            dict(zip(keys[: len(entry)], entry, strict=True))
            if isinstance(entry, list)
            else entry
            for entry in data.get(field, [])
        ]
    for patch in data["landscape"]:
        patch["assets"] = [
            data["assets"][i]["id"]
            if isinstance(i, int) and 0 <= i < len(data["assets"])
            else i
            for i in patch["assets"]
        ]
    if data.get("scatter_assets") is not None:
        data["scatter_assets"] = [
            data["assets"][i]["id"]
            if isinstance(i, int) and 0 <= i < len(data["assets"])
            else i
            for i in data["scatter_assets"]
        ]
    ids = {m["id"] for m in data.get("motifs", [])}

    data["activity_sites"] = {
        k.removesuffix("_center")
        if k not in ids and k.removesuffix("_center") in ids
        else k: v
        for k, v in data.get("activity_sites", {}).items()
    }
    return data


def floating_assets(assets):
    floating = []
    for asset in assets:
        parts = asset.parts
        grounded = {i for i, p in enumerate(parts) if p[2] - p[5] / 2 <= 0.1}
        while True:
            connected = {
                i
                for i, p in enumerate(parts)
                if any(
                    all(
                        abs(p[d] - parts[j][d])
                        <= (p[d + 3] + parts[j][d + 3]) / 2 + 0.04
                        for d in range(3)
                    )
                    for j in grounded
                )
            }
            if connected <= grounded:
                break
            grounded |= connected
        if len(grounded) != len(parts):
            floating.append(asset.id)
    return floating


def apply_scatter_review(plan, scatter_assets, activity_sites=None):
    """Keep authored objects, removing only their unanchored random placement references."""
    plan = deepcopy(plan)
    plan["scatter_assets"] = list(dict.fromkeys(scatter_assets))
    allowed = set(scatter_assets)
    plan["landscape"] = [
        {**patch, "assets": [a for a in patch["assets"] if a in allowed]}
        for patch in plan.get("landscape", [])
        if set(patch["assets"]) & allowed
    ]
    if activity_sites:
        plan["activity_sites"] = {**plan.get("activity_sites", {}), **activity_sites}
    reviewed = Region.model_validate(plan).model_dump(mode="json")
    authored = {m["id"]: m for m in plan["motifs"]}
    reviewed["motifs"] = [{**authored[m["id"]], **m} for m in reviewed["motifs"]]
    return reviewed


def parse_region(raw):
    data = expand_region(raw)
    summary = data.get("summary")
    if isinstance(summary, str) and len(summary) > 160:
        data["summary"] = summary[:157].rstrip() + "..."
    if data.get("version", 1) == 2:
        region = Region.model_validate(data)
        if floating := floating_assets(region.assets):
            raise ValueError("unsupported asset parts: " + json.dumps(floating))
        return region
    for asset in data.get("assets", []):
        parts = Asset.model_validate(asset).parts
        radius = max(abs(p[d]) + p[d + 3] / 2 for p in parts for d in (0, 1))
        scale = min(1.0, 1.8 / radius)
        asset.pop("size", None)
        asset["parts"] = [[v * scale for v in p] for p in parts]
    for motif in data.get("motifs", []):
        if motif.get("building") and motif.get("floors") == 2:
            from .compiler import two_floor_blocks

            two_floor_blocks(motif["building"])
    return Region.model_validate(data)


CAMERA = {
    "position": [-40, -0.5, 2.05],
    "orientation": {"yaw": 270, "pitch": 0, "roll": 0},
    "horizontal_fov_deg": 90,
    "display_resolution": [960, 540],
    "render_resolution": [1280, 720],
    "near": 0.05,
    "far": 48,
}


def context(request):
    cx, cy = request["chunk"]["x"], request["chunk"]["y"]
    seed = request.get("generation_seed", 42)
    x, y = cx * 16 + 8, cy * 16 + 8
    opening = request.get("opening")
    if opening is not None:
        area = prompt_opening.surface(opening, x, y)
        neighbors = [
            (n.get("world_facts") or {}).get("live_content")
            for n in request.get("neighbor_context", [])
        ]
        return {
            "chunk": [cx, cy],
            "biome": "sea" if area["water"] else "prompt_ground",
            "land_use": area["label"],
            "height_m": 0.35,
            "slope_range_m": 0.0,
            "building_allowed": prompt_opening.building_allowed(opening, cx, cy),
            "neighbors": [n for n in neighbors if n][-4:],
        }
    corners = [(cx * 16 + a, cy * 16 + b) for a in (0, 8, 16) for b in (0, 8, 16)]
    build = all(
        town_distance(a, b) <= 48
        and river_distance(a, b, seed) > 32
        and coast(b, seed) - a > 48
        for a, b in corners
    )
    neighbors = [
        (n.get("world_facts") or {}).get("live_content")
        for n in request.get("neighbor_context", [])
    ]
    return {
        "chunk": [cx, cy],
        "biome": biome(x, y, seed),
        "height_m": round(height(x, y, seed), 1),
        "slope_range_m": round(
            max(height(a, b, seed) for a, b in corners)
            - min(height(a, b, seed) for a, b in corners),
            1,
        ),
        "building_allowed": build,
        "neighbors": [n for n in neighbors if n][-4:],
    }


def base_terrain(request, cx, cy):
    if request.get("opening") is not None:
        return prompt_opening.terrain(request["opening"], cx, cy, CAMERA)
    return terrain(cx, cy, request.get("generation_seed", 42), CAMERA)


EMPTY = Motif(
    id="keep_empty",
    label="No extra local objects",
    description="Keep the planned landscape and routes",
)


def selected_motif(region, key):
    return EMPTY if key == EMPTY.id else next(m for m in region.motifs if m.id == key)


def local_sites(request, region, key):
    if key not in region.activity_sites:
        return (
            [] if region.version == 2 and selected_motif(region, key).building else None
        )
    cx, cy = request["chunk"]["x"], request["chunk"]["y"]
    rx, ry = region_key(cx, cy)
    return [
        (rx * 128 + x, ry * 128 - 64 + y)
        for x, y in region.activity_sites[key]
        if cx * 16 <= rx * 128 + x < (cx + 1) * 16
        and cy * 16 <= ry * 128 - 64 + y < (cy + 1) * 16
    ]


def town_plots(request):
    rx, ry = region_key(request["chunk"]["x"], request["chunk"]["y"])
    plots = []
    for cx in range(rx * 8, (rx + 1) * 8):
        for cy in range(ry * 8 - 4, ry * 8 + 4):
            r = {**request, "chunk": {"x": cx, "y": cy}}
            if context(r)["building_allowed"]:
                plots.append([cx * 16 + 8 - rx * 128, cy * 16 + 8 - (ry * 128 - 64)])
    return plots


def house_signature(building, floors):
    from .compiler import _uncovered_rectangles

    w, d = building["size"]
    blocks = [b["bounds_xy"] for b in building.get("blocks", [])]
    gaps = _uncovered_rectangles((0, 0, w, d), blocks) if blocks else []
    return (w, d, building["height"], floors, tuple(sorted(tuple(r) for r in gaps)))


def place_town(region, request, neighbors=(), neighbor_designs=()):
    """Keep each model-authored house once, with usable gaps and clear roads."""
    from .compiler import _nearest_clear_center

    rx, ry = region_key(request["chunk"]["x"], request["chunk"]["y"])
    ox, oy = rx * 128, ry * 128 - 64
    plots = town_plots(request)
    occupied = list(neighbors)
    used = set()
    opening_bounds = []
    if request.get("opening") is not None:
        opening_bounds = [
            prompt_opening.Landmark.model_validate(item).bounds()
            for key, _, item in prompt_opening.landmarks(request["opening"])
            if region_key(*key) == (rx, ry)
        ]
        occupied.extend(opening_bounds)
    houses = [m for m in region.motifs if m.building]
    if request.get("opening") is not None and houses and not plots:
        raise ValueError(
            "No building plots are available. Set building to null and use suitable outdoor facilities."
        )
    if plots and request.get("opening") is None and not 2 <= len(houses) <= 4:
        raise ValueError(
            "A buildable town district needs two to four distinct buildings."
        )
    seen = {house_signature(h["building"], h["floors"]) for h in neighbor_designs}
    for m in houses:
        signature = house_signature(m.building.model_dump(mode="json"), m.floors)
        if signature in seen:
            raise ValueError(
                f"{m.id}: The outline, size and height duplicate an existing building. Change its geometry."
            )
        seen.add(signature)
    for motif in tuple(region.motifs):
        if not motif.building:
            continue
        sites = region.activity_sites.get(motif.id, [])
        if len(sites) != 1:
            raise ValueError(
                f"{motif.id}: building needs exactly one activity_sites center"
            )
        target = [ox + sites[0][0], oy + sites[0][1]]
        candidates = []
        for px, py in plots:
            cx, cy = int((ox + px) // 16), int((oy + py) // 16)
            if (cx, cy) in used:
                continue
            _, roads = base_terrain(request, cx, cy)
            roads += design_routes(region, cx, cy, request.get("opening"))
            obstacles = [r["bounds_xy"] for r in building_corridors(roads, cx, cy)]
            obstacles.extend([a - 6, b - 6, c + 6, d + 6] for a, b, c, d in occupied)
            obstacles.extend(request.get("protected_bounds", []))
            try:
                center = _nearest_clear_center(
                    target,
                    motif.building.size,
                    [(cx * 16 + 1.2, cy * 16 + 1.2, cx * 16 + 14.8, cy * 16 + 14.8)],
                    obstacles,
                )
            except ValueError:
                continue
            candidates.append((math.dist(center, target), cx, cy, center))
        if not candidates:
            if opening_bounds and len(region.motifs) > 3:
                region.motifs.remove(motif)
                region.activity_sites.pop(motif.id, None)
                continue
            raise ValueError(
                f"{motif.id}: no spaced building plot fits; reduce building size or count"
            )
        _, cx, cy, (x, y) = min(candidates)
        w, d = motif.building.size
        region.activity_sites[motif.id] = [(round(x - ox, 6), round(y - oy, 6))]
        used.add((cx, cy))
        occupied.append([x - w / 2, y - d / 2, x + w / 2, y + d / 2])
    return region


def questions_for(request, region):
    ctx = context(request)
    motifs = [
        m
        for m in region.motifs
        if (m.building is None or ctx["building_allowed"])
        and local_sites(request, region, m.id) != []
    ]
    planned = [m for m in motifs if m.building and local_sites(request, region, m.id)]

    if planned:
        motifs = planned
    else:
        motifs.append(EMPTY)
    if region.version == 2 and ctx["building_allowed"]:
        from .compiler import _nearest_clear_center

        x, y = request["chunk"]["x"] * 16, request["chunk"]["y"] * 16
        _, roads = base_terrain(request, request["chunk"]["x"], request["chunk"]["y"])
        roads += design_routes(
            region, request["chunk"]["x"], request["chunk"]["y"], request.get("opening")
        )
        obstacles = [
            r["bounds_xy"]
            for r in building_corridors(
                roads, request["chunk"]["x"], request["chunk"]["y"]
            )
        ]
        fitting = []
        for motif in motifs:
            if motif.building:
                try:
                    _nearest_clear_center(
                        (x + 8, y + 8),
                        motif.building.size,
                        [(x + 1.2, y + 1.2, x + 14.8, y + 14.8)],
                        obstacles,
                    )
                except ValueError:
                    continue
            fitting.append(motif)
        motifs = fitting
    terrain_label = (
        ctx.get("land_use")
        or {
            "town": "town district",
            "river": "river and bridge",
            "riverbank": "riverbank",
            "mountain": "hillside",
            "woodland": "woodland",
            "meadow": "meadow",
            "coast": "coast",
            "sea": "sea",
        }[ctx["biome"]]
    )
    purpose = (
        "Provide town services and public buildings"
        if ctx["building_allowed"]
        else "Keep the outdoor character and suit the local terrain"
    )
    if request.get("opening") is not None:
        purpose = "Follow the regional theme and local facilities"
    counts = Counter(
        n.get("content_id") or n.get("content")
        for n in ctx["neighbors"]
        if n.get("region") == region.title
    )
    used = ", ".join(
        f"{m.id}/{m.label} used in {counts[m.id] + counts[m.label]} chunks"
        for m in motifs
    )
    state = (
        f"Region: {region.title}, {region.summary}. Chunk: {terrain_label}, height range {ctx['slope_range_m']} m. Purpose: {purpose}. "
        + f"{'Building allowed' if ctx['building_allowed'] else 'Outdoor only'}. Nearby motif counts: {used}."
    )
    if region.landscape:
        state += " Planned landscape and site facilities remain. Choose extra local content only."
    if planned:
        state += f" This is the reserved site for {planned[0].label}. Place it here."
    questions = {
        "content": {
            "type": "choice",
            "instructions": "Choose content that suits the terrain and purpose. Prefer underused options when appropriate and avoid repeated buildings.",
            "criteria": {m.id: m.label + ": " + m.description for m in motifs},
        },
        "density": {
            "type": "choice",
            "instructions": "Choose a density for additional local objects. Keep planned landscape and site facilities.",
            "criteria": {
                "empty": "Keep planned landscape only",
                "single": "one group",
                "sparse": "sparse, two groups",
                "medium": "moderate, four groups",
                "dense": "dense, seven groups of natural objects",
            },
        },
        "layout": {
            "type": "choice",
            "instructions": "Choose a distribution that suits terrain and nearby uses. Keep clear of roads and water.",
            "criteria": {
                "roadside": "roadside use and seating",
                "cluster": "group at a shared activity site",
                "scattered": "scattered outdoors and on slopes",
            },
        },
    }
    if region.layouts:
        questions["layout"]["criteria"] = {v.id: v.label for v in region.layouts}
    return {k: state for k in questions}, questions, ctx


def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def landscape_candidates(request, region):
    """Sample the authored continuous cover independently of optional local activity."""
    cx, cy = request["chunk"]["x"], request["chunk"]["y"]
    rx, ry = region_key(cx, cy)
    ox, oy = rx * 128, ry * 128 - 64
    seed = request.get("generation_seed", 42)
    points = []
    for ix in range(4):
        for iy in range(4):
            rng = random.Random(f"landscape:{seed}:{cx * 4 + ix}:{cy * 4 + iy}")
            x, y = (
                cx * 16 + ix * 4 + 2 + rng.uniform(-1, 1),
                cy * 16 + iy * 4 + 2 + rng.uniform(-1, 1),
            )
            patches = [
                p
                for p in region.landscape
                if p.rect[0] <= x - ox < p.rect[2] and p.rect[1] <= y - oy < p.rect[3]
            ]
            if not patches or any(p.density == 0 for p in patches):
                continue
            density = sum(p.density for p in patches)
            if rng.random() >= min(16, density) / 16:
                continue
            patch = rng.choices(patches, weights=[p.density for p in patches], k=1)[0]
            points.append(
                (
                    f"{ix}_{iy}",
                    rng.choice(patch.assets),
                    (x, y),
                    rng.uniform(-180, 180),
                    rng.uniform(*patch.scale),
                )
            )
    return points


def compile_content(request, region, choices):
    cx, cy = request["chunk"]["x"], request["chunk"]["y"]
    seed = request.get("generation_seed", 42)
    motif = selected_motif(region, choices["content"])
    doc, roads = base_terrain(request, cx, cy)
    if region.version == 2:
        roads.extend(design_routes(region, cx, cy, request.get("opening")))
    blocked = [r["bounds_xy"] for r in roads if "polygon" not in r] + list(
        request.get("protected_bounds", [])
    )
    floors = 0
    if motif.building is not None:
        sites = local_sites(request, region, motif.id)
        if not context(request)["building_allowed"] or sites == []:
            raise ValueError("building needs its own planned plot on suitable terrain")
        b = motif.building.model_dump(mode="json")
        if motif.floors == 2 and region.version == 1:
            from .compiler import two_floor_blocks

            two_floor_blocks(b)
        plan = {
            "scene_type": motif.label,
            "terrain_theme": "meadow",
            "elevation_delta": 0,
            "areas": [],
            "building": b,
            "landmarks": [],
        }
        built = compile_plan(
            plan,
            cx,
            cy,
            {
                **request,
                "neighbor_context": [],
                **({"building_center": sites[0]} if sites else {}),
                "regional_routes": building_corridors(roads, cx, cy)
                if region.version == 2
                else roads,
            },
        ).model_dump(mode="json")
        if region.version == 2:
            built["objects"] = [
                o for o in built["objects"] if "_regional_" not in o["id"]
            ]
        if motif.floors == 2:
            if region.version == 2:
                custom_upper_floor(built, b["height"], b)
            else:
                from .compiler import upper_floor

                r = {"world": built, "request": {"x": cx, "y": cy}}
                upper_floor(r)
                built = r["world"]

        if request.get("opening") is not None:
            ground = prompt_opening.surface(request["opening"], *sites[0])
            for s in built["spaces"]:
                if s["kind"] == "outdoor":
                    s["floor_color"] = ground["color"]
        doc = built
        floors = motif.floors
        for s in doc["spaces"]:
            s["floor_z"] += 0.35
            s["ceiling_z"] += 0.35
            if s.get("floor_z_vertices"):
                s["floor_z_vertices"] = [z + 0.35 for z in s["floor_z_vertices"]]
            for o in s.get("openings", []):
                o["bottom_z"] += 0.35
                o["top_z"] += 0.35
            if s["kind"] != "outdoor":
                xs, ys = zip(*s["floor_polygon"])
                blocked.append(
                    [min(xs) - 0.8, min(ys) - 0.8, max(xs) + 0.8, max(ys) + 0.8]
                )
        for o in doc["objects"]:
            o["center"][2] += 0.35
        decorate_building(
            doc, motif.facade, add_windows=b.get("furnishing_coordinates") != "building"
        )
        from .compiler import opening_frame_objects

        doc["objects"] = [
            o
            for o in doc["objects"]
            if o["category"] not in ("door_frame_surface", "window_frame_surface")
        ]
        doc["objects"].extend(opening_frame_objects(doc["spaces"]))
        from .compiler import _opening_world_segment

        outdoor = [
            SpaceConfig.model_validate(s)
            for s in doc["spaces"]
            if s["kind"] == "outdoor"
        ]
        for raw in doc["spaces"]:
            if raw["kind"] == "outdoor":
                continue
            room = SpaceConfig.model_validate(raw)
            for opening in room.openings:
                if "window" in opening.id:
                    continue
                a, b = _opening_world_segment(room, opening)
                dx, dy = b[0] - a[0], b[1] - a[1]
                length = math.hypot(dx, dy)
                nx, ny = dy / length, -dx / length
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                if not any(
                    (z := floor_height_at(s, [mx + nx * 0.6, my + ny * 0.6]))
                    is not None
                    and abs(z - opening.bottom_z) < 0.1
                    for s in outdoor
                ):
                    continue
                access = [
                    a,
                    b,
                    [a[0] + nx * 3, a[1] + ny * 3],
                    [b[0] + nx * 3, b[1] + ny * 3],
                ]
                blocked.append(
                    [
                        min(p[0] for p in access) - 0.4,
                        min(p[1] for p in access) - 0.4,
                        max(p[0] for p in access) + 0.4,
                        max(p[1] for p in access) + 0.4,
                    ]
                )
    if region.version == 2:
        doc, roads = designed_terrain(
            doc, roads, region, cx, cy, seed, opening=request.get("opening")
        )
    supports = [
        SpaceConfig.model_validate(s) for s in doc["spaces"] if s["kind"] == "outdoor"
    ]
    rng = random.Random(f"{seed}:{cx}:{cy}:{choices}")
    layout = next((v for v in region.layouts if v.id == choices["layout"]), None)
    if layout:
        candidates = [
            (
                cx * 16 + x + rng.uniform(-layout.jitter, layout.jitter),
                cy * 16 + y + rng.uniform(-layout.jitter, layout.jitter),
            )
            for _ in range(6)
            for x, y in layout.points
        ]
    else:
        candidates = [
            (cx * 16 + x, cy * 16 + y)
            for x in (2.5, 5.25, 8, 10.75, 13.5)
            for y in (2.5, 5.25, 8, 10.75, 13.5)
        ]
    rng.shuffle(candidates)
    if choices["layout"] == "cluster":
        anchor = rng.choice(candidates)
        candidates.sort(key=lambda p: math.dist(p, anchor))
    elif choices["layout"] == "roadside" and roads:
        candidates.sort(
            key=lambda p: min(
                max(r[0] - p[0], p[0] - r[2], r[1] - p[1], p[1] - r[3], 0)
                for r in blocked[: len(roads)]
            )
        )
    sites = local_sites(request, region, motif.id)
    if sites is not None:
        candidates = sites
    assets = {a.id: a for a in region.assets}
    wanted = (
        {"empty": 0, "single": 1, "sparse": 2, "medium": 4, "dense": 7}[
            choices["density"]
        ]
        if motif.assets
        else 0
    )
    if sites is not None and motif.assets:
        wanted = len(sites)
    placements = []

    def place(asset, candidates, yaw, scale, prefix, layer, water=False):
        angle = math.radians(yaw)
        cos, sin = math.cos(angle), math.sin(angle)

        def bounds(parts):
            ax0 = min(p[0] - p[3] / 2 for p in parts)
            ax1 = max(p[0] + p[3] / 2 for p in parts)
            ay0 = min(p[1] - p[4] / 2 for p in parts)
            ay1 = max(p[1] + p[4] / 2 for p in parts)
            if len(asset.parts) == 1 and layer != "opening":
                from app.renderer.visible_boxes import box_category

                if box_category(asset.label) == "tree":
                    a, b, c, sx, sy, sz = asset.parts[0]
                    radius = max(sx, sy, 0.65 * sz) / 2
                    ax0, ax1, ay0, ay1 = a - radius, a + radius, b - radius, b + radius
            corners = [
                (scale * (a * cos - b * sin), scale * (a * sin + b * cos))
                for a in (ax0, ax1)
                for b in (ay0, ay1)
            ]
            return (
                min(p[0] for p in corners),
                min(p[1] for p in corners),
                max(p[0] for p in corners),
                max(p[1] for p in corners),
            )

        contact = (
            [p for p in asset.parts if p[2] - p[5] / 2 <= 0.1]
            if layer == "landscape"
            else asset.parts
        )
        body = (
            [p for p in asset.parts if scale * (p[2] - p[5] / 2) <= 2.2]
            if layer == "landscape"
            else asset.parts
        )
        ax0, ay0, ax1, ay1 = bounds(body)
        sx0, sy0, sx1, sy1 = bounds(contact)
        for x, y in candidates:
            rect = [x + ax0 - 0.25, y + ay0 - 0.25, x + ax1 + 0.25, y + ay1 + 0.25]
            if (
                region.version == 2
                and layer != "opening"
                and not (
                    cx * 16 <= rect[0] < rect[2] <= (cx + 1) * 16
                    and cy * 16 <= rect[1] < rect[3] <= (cy + 1) * 16
                )
            ):
                continue
            if any(overlap(rect, r) for r in blocked):
                continue
            if any(
                clip_polygon(rect_polygon(rect), r["polygon"])
                for r in roads
                if "polygon" in r
            ):
                continue
            if water:
                water_surface = next(
                    (
                        obj
                        for obj in doc["objects"]
                        if obj["category"] in ("sea_surface", "river_surface")
                        and all(
                            abs(p - v) <= d / 2
                            for p, v, d in zip(
                                (x, y), obj["center"], obj["extent_local"]
                            )
                        )
                    ),
                    None,
                )
                if water_surface is None:
                    continue
                z = water_surface["center"][2] + water_surface["extent_local"][2] / 2
                relations = {"supported_by": water_surface["id"]}
            else:
                samples = [
                    (x, y),
                    (x + sx0, y + sy0),
                    (x + sx1, y + sy0),
                    (x + sx1, y + sy1),
                    (x + sx0, y + sy1),
                ]
                if layer == "opening":
                    samples = [(x, y)]
                support = []
                for point in samples:
                    hits = [
                        (s, z)
                        for s in supports
                        if (z := floor_height_at(s, point)) is not None
                    ]
                    if not hits:
                        break
                    support.append(min(hits, key=lambda v: v[1]))
                if (
                    len(support) != len(samples)
                    or max(z for s, z in support) - min(z for s, z in support) > 1.2
                ):
                    continue
                s, z = support[0]
                if layer == "activity":
                    z = max(v for _, v in support)
                relations = {"contained_in": s.id, "supported_by": s.id + ".floor"}
            for j, (a, b, c, sx, sy, sz) in enumerate(asset.parts):
                obj = {
                    "id": f"{prefix}_{j}",
                    "category": asset.label,
                    "center": [
                        x + scale * (a * cos - b * sin),
                        y + scale * (a * sin + b * cos),
                        z + scale * c,
                    ],
                    "rotation": {"yaw": yaw, "pitch": 0, "roll": 0},
                    "extent_local": [scale * sx, scale * sy, scale * sz],
                    "appearance": {
                        "color": asset.colors[j] if asset.colors else asset.color
                    },
                    "relations": relations,
                }
                if region.version == 2 and len(asset.parts) > 1:
                    obj["instance_id"] = prefix
                doc["objects"].append(obj)
            blocked.append(rect)
            placements.append(
                {
                    "asset": asset.id,
                    "label": asset.label,
                    "at": [x, y, z],
                    "bounds_xy": rect,
                    "layer": layer,
                    "scale": scale,
                }
            )
            return True
        return False

    initial_count = 0
    if request.get("opening") is not None:
        for key, spec, item in prompt_opening.landmarks(request["opening"]):
            if key == (cx, cy):
                if not place(
                    DesignAsset.model_validate(spec),
                    [item["center_xy"]],
                    item["yaw"],
                    prompt_opening.template_scale(item),
                    f"live_{cx}_{cy}_{spec['id']}",
                    "opening",
                    water=item.get("support") == "water",
                ):
                    raise ValueError(
                        f"Cannot place opening landmark {item['label']}. Check side routes and support."
                    )
                initial_count += 1
            else:
                bounds = prompt_opening.Landmark.model_validate(item).bounds()
                if overlap(bounds, [cx * 16, cy * 16, (cx + 1) * 16, (cy + 1) * 16]):
                    blocked.append(bounds)
    for i in range(wanted):
        asset = assets[motif.assets[i % len(motif.assets)]]
        place(
            asset,
            candidates,
            layout.yaw if layout else 0,
            1,
            f"live_{cx}_{cy}_{i}",
            "activity",
        )
    wanted += initial_count
    for planned in region.motifs:
        if planned.id == motif.id or planned.building or not planned.assets:
            continue
        planned_sites = local_sites(request, region, planned.id)
        if not planned_sites:
            continue
        wanted += len(planned_sites)
        for i, point in enumerate(planned_sites):
            place(
                assets[planned.assets[i % len(planned.assets)]],
                [point],
                layout.yaw if layout else 0,
                1,
                f"live_{cx}_{cy}_site_{planned.id}_{i}",
                "activity",
            )
    activity_placed = len(placements)
    landscape = landscape_candidates(request, region)
    for key, asset_id, point, yaw, scale in landscape:
        place(
            assets[asset_id],
            [point],
            yaw,
            scale,
            f"live_{cx}_{cy}_land_{key}",
            "landscape",
        )
    return coarse_world(WorldConfig.model_validate(doc)).model_dump(mode="json"), {
        "requested": wanted + len(landscape),
        "placed": len(placements),
        "placements": placements,
        "floors": floors,
        "activity_placed": activity_placed,
        "landscape_requested": len(landscape),
        "landscape_placed": len(placements) - activity_placed,
        "design_version": region.version,
        "limitations": [
            "Static boxes preserve main rivers and regional roads; placement counts depend on available space."
        ],
    }


class LiveExplorer:
    def __init__(self, planner, output):
        self.planner = planner
        self.output = output

    def ask(
        self,
        purpose,
        instructions,
        state,
        max_new_tokens=4096,
        conversation_id="world/legacy",
        output_schema=None,
    ):
        if purpose == "live_region":
            output_schema = Region.model_json_schema()
            output_schema["required"] = [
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
            if state.get("opening_brief") and not state["town_plots"]:
                output_schema["$defs"]["Motif"]["properties"]["building"] = {
                    "type": "null",
                    "default": None,
                }
            max_new_tokens = 4400
            instructions += """\nDeepSeek serialization: use named JSON objects matching the supplied schema for all records, instead of the compact positional variants described above. Use exact string IDs such as "a0" everywhere an asset is referenced. An asset example is {"id":"a0","label":"pine tree","color":[56,110,69],"parts":[[0,0,1.5,1.1,1.1,3.0]]}. Each part is [x,y,z,width,depth,height]. Ordinary assets have exactly one part with z=height/2. For multi-part trees, adjacent parts must touch and the bottom part must sit at z=0. Include version=2, at least two layouts and at least two landscape patches. Keep JSON readable and valid."""
            if state.get("opening_brief"):
                instructions += " Landscape patches with density 0 must still reference one existing scatter asset ID."
        elif purpose == "live_local_chunk":
            world = hashlib.sha256(conversation_id.encode()).hexdigest()[:16]
            conversation_id = f"world/local-{world}"
            max_new_tokens = min(max_new_tokens, 128)
        return self.planner.ask(
            purpose, instructions, state, max_new_tokens, conversation_id, output_schema
        )

    def opening_request(self, request):
        if "opening" in request:
            return request
        path = self.output / request["world_id"] / "opening.json"
        return (
            {**request, "opening": json.loads(path.read_text())}
            if path.is_file()
            else request
        )

    def building_sites(self, plan, request):
        houses = [m for m in plan.motifs if m.building]
        if not houses or all(
            len(plan.activity_sites.get(m.id, [])) == 1 for m in houses
        ):
            return plan
        point = {
            "type": "array",
            "items": {"type": "number", "minimum": 0, "maximum": 127.999},
            "minItems": 2,
            "maxItems": 2,
        }
        sites = {
            "type": "object",
            "properties": {
                m.id: {"type": "array", "items": point, "minItems": 1, "maxItems": 1}
                for m in houses
            },
            "required": [m.id for m in houses],
            "additionalProperties": False,
        }
        result = self.ask(
            "live_region_building_sites",
            "Assign one centre to each distinct building, keyed by its original motif ID. Respect town_plots, building sizes and existing facilities. Leave at least 6 m between buildings and space for yards. Preserve designs. Coordinates are local 0–128 m. Return compact JSON.",
            {
                "houses": [m.model_dump(mode="json") for m in houses],
                "town_plots": town_plots(request),
                "existing_sites": plan.activity_sites,
            },
            max_new_tokens=300,
            conversation_id=f"world/{request['world_id']}",
            output_schema={
                "type": "object",
                "properties": {"activity_sites": sites},
                "required": ["activity_sites"],
                "additionalProperties": False,
            },
        )
        plan.activity_sites.update(result["activity_sites"])
        return plan

    def neighbor_buildings(self, request):
        rx, ry = region_key(request["chunk"]["x"], request["chunk"]["y"])
        houses = []
        for path in (self.output / request["world_id"] / "regions").glob("*.json"):
            nx, ny = map(int, path.stem.split("_"))
            if (nx, ny) == (rx, ry) or max(abs(nx - rx), abs(ny - ry)) > 1:
                continue
            plan = json.loads(path.read_text())["plan"]
            for m in plan["motifs"]:
                if not m.get("building"):
                    continue
                w, d = m["building"]["size"]
                for x, y in plan.get("activity_sites", {}).get(m["id"], []):
                    x += nx * 128
                    y += ny * 128 - 64
                    houses.append(
                        {
                            "label": m["label"],
                            "building": m["building"],
                            "floors": m["floors"],
                            "facade": m.get("facade"),
                            "bounds": [x - w / 2, y - d / 2, x + w / 2, y + d / 2],
                        }
                    )
        return houses

    def review_town(self, record, request):
        if record.get("town_layout_version") == 2 or not any(
            m.get("building") for m in record["plan"]["motifs"]
        ):
            return record
        schema = Region.model_json_schema()
        motif = schema["$defs"]["Motif"]
        motif["properties"]["building"] = {"$ref": "#/$defs/PlannedBuilding"}
        motif["properties"]["facade"] = {"$ref": "#/$defs/Facade"}
        motif["properties"]["assets"] = {"type": "array", "maxItems": 0}
        motif["required"] = [
            "id",
            "label",
            "description",
            "assets",
            "building",
            "floors",
            "facade",
            "layout_usage",
        ]
        schema["properties"] = {
            "motifs": {
                "type": "array",
                "items": {"$ref": "#/$defs/Motif"},
                "minItems": 2,
                "maxItems": 4,
            },
            "activity_sites": schema["properties"]["activity_sites"],
        }
        schema["required"] = ["motifs", "activity_sites"]
        schema["additionalProperties"] = False
        neighbors = self.neighbor_buildings(request)
        state = {
            **record["state"],
            "town_plots": town_plots(request),
            "neighbor_buildings": neighbors,
        }
        start = time.perf_counter()
        error = None
        for attempt in range(4):
            instructions = (
                "Replan only motifs and activity_sites for the 128 m town. Make 2–4 independently designed buildings with different footprints, proportions, height and color. Use a single storey and one whole-building block."
                + PROMPT.split("Building format:", 1)[1].split("Layout format:", 1)[0]
            )
            instructions += "Use named JSON objects for motifs, building, blocks and facade. Set layout_usage to residential, lodging, workshop or open. Include room_type, position, size, height, door_side and blocks with room_type and bounds_xy. Preserve existing furnishings."
            if attempt == 0:
                patch = self.ask(
                    "live_region_town_layout",
                    instructions,
                    state,
                    max_new_tokens=2400,
                    conversation_id=f"world/{request['world_id']}",
                    output_schema=schema,
                )
            else:
                correction = self.ask(
                    "live_region_town_repair",
                    "Correct only the geometry named in validation_error. Return motifs with the affected IDs and their complete corrected buildings. Use floors:1 and one whole-building block. Preserve accepted buildings, existing purposes and sites. Return compact JSON.",
                    {"previous_design": patch, "validation_error": error},
                    max_new_tokens=1400,
                    conversation_id=f"world/{request['world_id']}",
                )
                fixes = {m["id"]: m for m in correction["motifs"]}
                patch["motifs"] = [
                    {**m, **fixes.get(m["id"], {})} for m in patch["motifs"]
                ]
                if "activity_sites" in correction:
                    patch["activity_sites"] = correction["activity_sites"]
            merged = deepcopy(record["plan"])
            old = {m["id"] for m in merged["motifs"] if m.get("building")}
            merged["motifs"] = [
                m for m in merged["motifs"] if not m.get("building")
            ] + patch["motifs"]
            merged["activity_sites"] = {
                k: v
                for k, v in merged.get("activity_sites", {}).items()
                if k not in old
            } | patch["activity_sites"]
            try:
                plan = place_town(
                    self.building_sites(parse_region(merged), request),
                    request,
                    [h["bounds"] for h in neighbors],
                    neighbors,
                )
                break
            except ValueError as exc:
                error = str(exc)
                state["previous_design"] = patch
                if attempt == 3:
                    raise
        record["plan"] = plan.model_dump(mode="json")
        record["town_layout_version"] = 2
        record["town_layout_seconds"] = time.perf_counter() - start
        return record

    def review_sites(self, record, world_id):
        if record["plan"].get("version", 1) != 2 or record.get(
            "activity_sites_reviewed"
        ):
            return record
        if "activity_sites" not in record["plan"]:
            assets = {a["id"]: a["label"] for a in record["plan"]["assets"]}
            motifs = [
                {
                    "id": m["id"],
                    "label": m["label"],
                    "purpose": m["description"],
                    "assets": [assets[a] for a in m["assets"]],
                }
                for m in record["plan"]["motifs"]
                if not m.get("building")
            ]
            point = {
                "type": "array",
                "prefixItems": [{"type": "number", "minimum": 8, "maximum": 120}] * 2,
                "minItems": 2,
                "maxItems": 2,
            }
            schema = {
                "type": "object",
                "properties": {
                    "activity_sites": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "array",
                            "items": point,
                            "maxItems": 6,
                        },
                    }
                },
                "required": ["activity_sites"],
                "additionalProperties": False,
            }
            patch = self.ask(
                "live_activity_sites",
                "Place existing outdoor proposals without changing terrain or objects. Omit activity sites for natural objects such as trees, stones and deadwood. Assign 1–3 purposeful sites near walkable routes for facilities such as benches, work tables and bridges. Use local 128 m coordinates and preserve building sites. Return activity_sites only.",
                {"state": record["state"], "motifs": motifs},
                max_new_tokens=240,
                conversation_id=f"world/{world_id}",
                output_schema=schema,
            )
            record["plan"]["activity_sites"] = patch["activity_sites"]
            Region.model_validate(record["plan"])
            record["activity_sites_seconds"] = self.planner.calls[-1]["seconds"]
        record["activity_sites_reviewed"] = True
        return record

    def repair_asset_support(self, raw, request, ids):
        schema = Region.model_json_schema()
        properties = {}
        options = {}
        for raw_asset in raw["assets"]:
            if raw_asset["id"] not in ids:
                continue
            asset = DesignAsset.model_validate(raw_asset)
            variants = {}
            for strategy in ("extend_support", "move_component"):
                parts = [list(p) for p in asset.parts]
                for _ in parts:

                    def connected(i, j):
                        return all(
                            abs(parts[i][d] - parts[j][d])
                            <= (parts[i][d + 3] + parts[j][d + 3]) / 2 + 0.04
                            for d in range(3)
                        )

                    grounded = {
                        i for i, p in enumerate(parts) if p[2] - p[5] / 2 <= 0.1
                    }
                    while True:
                        reach = {
                            i
                            for i in range(len(parts))
                            if any(connected(i, j) for j in grounded)
                        }
                        if reach <= grounded:
                            break
                        grounded |= reach
                    if len(grounded) == len(parts):
                        break

                    def gap(i, j):
                        return [
                            max(
                                0,
                                abs(parts[i][d] - parts[j][d])
                                - (parts[i][d + 3] + parts[j][d + 3]) / 2,
                            )
                            for d in range(3)
                        ]

                    i, j = min(
                        (
                            (i, j)
                            for i in grounded
                            for j in range(len(parts))
                            if j not in grounded
                        ),
                        key=lambda pair: sum(v * v for v in gap(*pair)),
                    )
                    if strategy == "extend_support":
                        for d in range(3):
                            lo, hi = (
                                parts[i][d] - parts[i][d + 3] / 2,
                                parts[i][d] + parts[i][d + 3] / 2,
                            )
                            qlo, qhi = (
                                parts[j][d] - parts[j][d + 3] / 2,
                                parts[j][d] + parts[j][d + 3] / 2,
                            )
                            lo = min(lo, qhi)
                            hi = max(hi, qlo)
                            parts[i][d] = (lo + hi) / 2
                            parts[i][d + 3] = hi - lo
                    else:
                        component = {j}
                        while True:
                            reach = {
                                k
                                for k in range(len(parts))
                                if any(connected(k, n) for n in component)
                            }
                            if reach <= component:
                                break
                            component |= reach
                        delta = [
                            max(
                                0,
                                parts[i][d]
                                - parts[i][d + 3] / 2
                                - (parts[j][d] + parts[j][d + 3] / 2),
                            )
                            - max(
                                0,
                                parts[j][d]
                                - parts[j][d + 3] / 2
                                - (parts[i][d] + parts[i][d + 3] / 2),
                            )
                            for d in range(3)
                        ]
                        for k in component:
                            for d in range(3):
                                parts[k][d] += delta[d]
                candidate = DesignAsset.model_validate(
                    {**asset.model_dump(mode="json"), "parts": parts}
                )
                if not floating_assets([candidate]):
                    variants[strategy] = candidate.model_dump(mode="json")
            options[asset.id] = variants
            properties[asset.id] = {
                "anyOf": [
                    {"type": "string", "enum": list(variants)},
                    {"$ref": "#/$defs/DesignAsset"},
                ]
            }
        schema["properties"] = {
            "repairs": {
                "type": "object",
                "properties": properties,
                "required": ids,
                "additionalProperties": False,
            }
        }
        schema["required"] = ["repairs"]
        schema["additionalProperties"] = False
        response = self.ask(
            "live_region_asset_support_repair",
            "Choose a repair for floating parts. extend_support extends an existing connection while keeping the main parts in place. move_component moves the disconnected assembly to its support while retaining its shape. "
            "Choose an operation ID or provide a complete replacement asset with the same ID, use and color. Return repairs keyed by asset ID.",
            {
                "assets": [a for a in raw["assets"] if a["id"] in ids],
                "geometry_options": options,
            },
            max_new_tokens=max(900, len(ids) * 500),
            conversation_id=f"world/{request['world_id']}",
            output_schema=schema,
        )
        repaired = []
        for identity, choice in response["repairs"].items():
            selected = options[identity][choice] if isinstance(choice, str) else choice
            if selected["id"] != identity:
                raise ValueError("geometry repair changed asset ID")
            repaired.append(selected)
        return {"assets": repaired}

    def review_landscape(self, record, request):

        if record.get("landscape_version") == 1:
            return record
        if record["plan"].get("landscape"):
            record["landscape_version"] = 1
            return record
        schema = Region.model_json_schema()
        available = 12 - len(record["plan"]["assets"])
        schema["properties"] = {
            k: schema["properties"][k]
            for k in ("assets", "landscape", "scatter_assets")
        }
        schema["properties"]["assets"].update(
            minItems=min(3, available), maxItems=min(6, available)
        )
        schema["properties"]["landscape"]["minItems"] = 2
        schema["properties"]["scatter_assets"] = {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 12,
        }
        schema["required"] = ["assets", "landscape", "scatter_assets"]
        schema["additionalProperties"] = False
        state = {
            "region": record["state"],
            "existing_assets": record["plan"]["assets"],
            "existing_sites": record["plan"].get("activity_sites", {}),
        }
        start = time.perf_counter()
        for attempt in range(3):
            patch = self.ask(
                "live_region_landscape",
                "Add landscape to the existing 128 m region. Return only new assets, landscape and scatter_assets using named fields. Preserve buildings, facilities, roads and objects. Choose unique asset IDs and scatter only suitable natural objects. "
                "Cover usable land with varying height, density and scale. Each patch uses label, rect, assets, density from 0 to 16 per 256 square metres, and scale from 0.5 to 1.5. "
                "Mix patches by density. Density 0 is a clearing. Keep furniture, fences, curbs, bridges and boundary hedges at purposeful activity sites. "
                "Most natural objects are 0.5–3 m wide and deep. Use one box for ordinary objects and 2–6 connected trunk and crown boxes for trees. Parts use [x,y,z,w,d,h] with RGB color and XY within ±6 m. Keep clear of roads, water and buildings.",
                state,
                max_new_tokens=2200,
                conversation_id=f"world/{request['world_id']}",
                output_schema=schema,
            )
            merged = {
                **record["plan"],
                "assets": record["plan"]["assets"] + patch["assets"],
                "landscape": patch["landscape"],
                "scatter_assets": list(
                    dict.fromkeys(
                        (record["plan"].get("scatter_assets") or [])
                        + patch["scatter_assets"]
                    )
                ),
            }
            try:
                ids = floating_assets(
                    Region.model_validate(expand_region(merged)).assets
                )
                if ids:
                    corrected = self.repair_asset_support(merged, request, ids)
                    fixes = {a["id"]: a for a in corrected["assets"]}
                    merged["assets"] = [fixes.get(a["id"], a) for a in merged["assets"]]
                plan = parse_region(merged)
                break
            except ValueError as exc:
                if attempt == 2:
                    raise
                state.update(previous_design=patch, validation_error=str(exc))
        record["plan"] = plan.model_dump(mode="json")
        record["landscape_version"] = 1
        record["landscape_seconds"] = time.perf_counter() - start
        return record

    def review_scattering(self, record, request):
        if record.get("scatter_placement_version") == 1:
            return record
        if record["plan"].get("scatter_assets") is not None:
            Region.model_validate(record["plan"])
            record["scatter_placement_version"] = 1
            return record
        plan = record["plan"]
        ids = [a["id"] for a in plan["assets"]]
        point = {
            "type": "array",
            "items": {"type": "number", "minimum": 0, "maximum": 127.999},
            "minItems": 2,
            "maxItems": 2,
        }
        sites = {
            m["id"]: {"type": "array", "items": point, "maxItems": 3}
            for m in plan["motifs"]
            if not m.get("building")
            and m["assets"]
            and m["id"] not in plan.get("activity_sites", {})
        }
        schema = {
            "type": "object",
            "properties": {
                "scatter_assets": {
                    "type": "array",
                    "items": {"type": "string", "enum": ids},
                    "maxItems": len(ids),
                },
                "activity_sites": {
                    "type": "object",
                    "properties": sites,
                    "additionalProperties": False,
                },
            },
            "required": ["scatter_assets", "activity_sites"],
            "additionalProperties": False,
        }
        state = {"region": record["state"], "plan": plan}
        start = time.perf_counter()
        for attempt in range(3):
            patch = self.ask(
                "live_region_scatter_review",
                "Review placement without redesigning objects. scatter_assets contains objects suited to random location and orientation. "
                "Furniture, fences, railings, curbs and boundary hedges belong at purposeful locations, separate from scattered ground cover. Preserve assets and established facilities. "
                "For facilities that lack sites, supply 0–3 suitable locations within the 128 m region. Preserve existing and building sites. "
                "Return scatter_assets and new activity_sites only, using compact JSON.",
                state,
                max_new_tokens=500,
                conversation_id=f"world/{request['world_id']}",
                output_schema=schema,
            )
            try:
                reviewed = apply_scatter_review(
                    plan, patch["scatter_assets"], patch["activity_sites"]
                )
                break
            except ValueError as exc:
                if attempt == 2:
                    raise
                state.update(previous_review=patch, validation_error=str(exc))
        record["plan"] = reviewed
        record["scatter_placement_version"] = 1
        record["scatter_review_seconds"] = time.perf_counter() - start
        return record

    def review_interiors(self, record, request):
        record = self.review_scattering(record, request)
        if record.get("asset_box_style_version") != 1:
            multipart = [
                a for a in record["plan"]["assets"] if len(a.get("parts", [])) > 1
            ]
            tree_assets = []
            if multipart:
                ids = [a["id"] for a in multipart]
                choice = self.ask(
                    "live_region_asset_box_style",
                    "Identify trees from their complete object labels. Return their existing IDs in tree_assets. Preserve trunk and crown parts for trees and one complete box for each other object. Keep labels and geometry unchanged.",
                    {
                        "assets": [
                            {"id": a["id"], "label": a["label"]} for a in multipart
                        ]
                    },
                    max_new_tokens=150,
                    conversation_id=f"world/{request['world_id']}",
                    output_schema={
                        "type": "object",
                        "properties": {
                            "tree_assets": {
                                "type": "array",
                                "items": {"type": "string", "enum": ids},
                                "maxItems": len(ids),
                            }
                        },
                        "required": ["tree_assets"],
                        "additionalProperties": False,
                    },
                )
                tree_assets = list(dict.fromkeys(choice["tree_assets"]))
                for asset in multipart:
                    if asset["id"] in tree_assets:
                        continue
                    parts = asset["parts"]
                    low = [min(p[d] - p[d + 3] / 2 for p in parts) for d in range(3)]
                    high = [max(p[d] + p[d + 3] / 2 for p in parts) for d in range(3)]
                    asset["parts"] = [
                        [(a + b) / 2 for a, b in zip(low, high)]
                        + [b - a for a, b in zip(low, high)]
                    ]
                    asset.pop("colors", None)
            record["tree_assets"] = tree_assets
            record["asset_box_style_version"] = 1
        if record.get("interior_design_version") == 7:
            return record
        from .fixed_layouts import select_fixed_layout

        schema = PlannedBuilding.model_json_schema()
        block = schema["$defs"]["PlannedBuildingBlock"]["properties"]
        furnishing_schema = deepcopy(schema["$defs"]["PlannedFurnishing"])
        furnishing_schema["required"] = [
            "id",
            "category",
            "center",
            "extent",
            "yaw",
            "color",
            "fixed",
            "mass",
        ]
        furnishing_schema["additionalProperties"] = False
        decoration_fields = ("floor_color", "wall_color", "ceiling_color")
        furnishing_instructions = (
            "Design colors and furnishings for a fixed floor plan. Preserve bounds_xy, room uses, privacy, topology, doors, windows and entrances. "
            "Design only state.room with the given block index; return block, floor_color, wall_color, ceiling_color and furnishings. Colors are RGB. "
            "Keep established windows and doors clear. "
            "Represent each complete, separate item as one box, including complete tables, chairs and beds. "
            "Use id, category, center:[x,y,z], extent:[width,depth,height], yaw, color:[R,G,B], fixed and mass. "
            "Use plain recognizable object names such as sofa, bed, dining table or wardrobe. "
            "Use building-wide XY measured from its southwest corner and Z from the current floor. "
            "Keep complete footprints within room bounds. "
            "Inset each XY bound by the associated half extent to find legal centres. Recheck all furnishings when anything protrudes. "
            "supported_by defaults to the floor. For a separate cup or plate on a table, use that table ID. "
            "Keep built-in counters and fixtures within the complete appliance box. A separate appliance on a counter must reference its support. "
            "Use fixed:false for floor items and fixed:true for mounted wall or ceiling items. "
            "Leave showers and other activity space physically open; place only actual fixtures. "
            "Furnish for the current room function using household_rooms and completed_room_items. "
            "Combined rooms cover their stated functions, including sleeping, living and dining or food preparation, washing and cooking. Provide a working kitchen function somewhere in a dwelling. "
            "Prioritize preparation, cleaning and cooking in kitchens, and toilet, sink and washing in bathrooms. Fit dining where space allows. "
            "An integrated counter can support several functions within a single box. "
            "Preserve the core functions of the current room. Use inspection_feedback to adjust nonessential objects and placement. "
            "When the compiler reports insufficient space, remove, reduce or relocate nonessential items and keep circulation clear. "
            "Typical top heights are 0.4–0.5 m for seating, 0.4–0.65 m for beds, 0.72–0.8 m for dining tables and 0.8–0.95 m for counters and basins. "
            "Subtract half the thickness to get center Z. Use material-appropriate colors and masses in kilograms. "
            "Leave at least 0.75 m in front of doors and usable access to beds, kitchen counters and dining places. Avoid overlap. "
            "For two-storey buildings use upper_furnishings with the same XY and Z relative to the second floor. Keep stairs clear on both floors. "
            "For validation errors, adjust only the colors and furnishings of the assigned room. Preserve approved geometry and other rooms. Return one compact JSON object."
        )

        started = time.perf_counter()
        rx, ry = record["state"]["region"]
        usages = {
            "residential": "residential",
            "living": "residential",
            "inn": "lodging",
            "workshop": "workshop",
            "storage": "open",
            "tower": "open",
        }
        for index, motif in enumerate(record["plan"]["motifs"]):
            if not motif.get("building") or motif.get("interior_design_version") == 7:
                continue
            original = deepcopy(motif["building"])
            usage = motif.get("layout_usage") or usages.get(original["room_type"])
            if usage is None:
                classified = self.ask(
                    "live_region_building_layout_usage",
                    "Choose the fixed layout use only. residential is housing, lodging is guest accommodation, workshop is for production, and open is for open interiors such as storage or viewing. Preserve names and purposes. Return layout_usage.",
                    {
                        "label": motif["label"],
                        "description": motif["description"],
                        "room_type": original["room_type"],
                    },
                    max_new_tokens=80,
                    conversation_id=f"world/{request['world_id']}",
                    output_schema={
                        "type": "object",
                        "properties": {
                            "layout_usage": {
                                "type": "string",
                                "enum": ["residential", "lodging", "workshop", "open"],
                            }
                        },
                        "required": ["layout_usage"],
                        "additionalProperties": False,
                    },
                )
                usage = classified["layout_usage"]
                motif["layout_usage"] = usage
                save(
                    self.output / request["world_id"] / "regions" / f"{rx}_{ry}.json",
                    record,
                )
            floors = motif.get("floors", 1)
            if floors == 2:
                geometry = PlannedBuilding.model_validate(
                    motif.get("interior_geometry") or original
                ).model_dump(mode="json")
                validate_stairs(PlannedBuilding.model_validate(geometry))
                geometry["furnishings"] = []
                for room in geometry["blocks"]:
                    room["furnishings"] = []
                    if room.get("upper_furnishings") is not None:
                        room["upper_furnishings"] = []
                    for color in ("floor_color", "wall_color", "ceiling_color"):
                        room[color] = None
                geometry["furnishing_coordinates"] = "building"
                layout_id = "preserved_two_storey"
                source = "preserved_two_storey"
                geometry.update(source=source, layout_id=layout_id)
                motif.pop("fixed_layout_version", None)
            else:
                layout = select_fixed_layout(original, usage=usage, floors=floors)
                geometry = layout.building.model_dump(mode="json")
                floors = layout.floors
                layout_id = layout.layout_id
                source = "fixed_layout"
                geometry.update(
                    fixed_layout_version=2, layout_id=layout_id, source=source
                )
                motif["fixed_layout_version"] = 2
            previous_geometry = {
                k: v
                for k, v in (motif.get("interior_geometry") or {}).items()
                if k != "fixed_layout_version"
            }
            for room in previous_geometry.get("blocks", []):
                room.setdefault("ceiling_height", None)
            actual_geometry = {
                k: v for k, v in geometry.items() if k != "fixed_layout_version"
            }
            if (
                previous_geometry != actual_geometry
                or motif.get("layout_id") != layout_id
            ):
                previous_rooms = motif.get("interior_furnishing_rooms", {})
                reusable = {}
                for number, room in enumerate(geometry["blocks"]):
                    matches = [
                        str(i)
                        for i, old in enumerate(previous_geometry.get("blocks", []))
                        if old["room_type"] == room["room_type"]
                        and old["bounds_xy"] == room["bounds_xy"]
                    ]
                    if len(matches) == 1 and matches[0] in previous_rooms:
                        reusable[str(number)] = {
                            **deepcopy(previous_rooms[matches[0]]),
                            "block": number,
                        }

                motif["interior_furnishing_rooms"] = reusable
                motif.pop("interior_room_feedback", None)
            motif["interior_geometry"] = deepcopy(geometry)
            motif["layout_id"] = layout_id
            motif["interior_layout_source"] = source
            motif["floors"] = floors
            motif.pop("interior_layout_feedback", None)
            width, depth = geometry["size"]
            footprint = [b["bounds_xy"] for b in geometry["blocks"]]
            fixed = {
                k: geometry[k]
                for k in ("room_type", "position", "size", "height", "door_side")
            }
            save(
                self.output / request["world_id"] / "regions" / f"{rx}_{ry}.json",
                record,
            )
            site = record["plan"]["activity_sites"][motif["id"]][0]
            cx, cy = (
                math.floor((rx * 128 + site[0]) / 16),
                math.floor((ry * 128 - 64 + site[1]) / 16),
            )
            test_request = {
                **request,
                "chunk": {"x": cx, "y": cy},
                "bounds_xy": [cx * 16, cy * 16, (cx + 1) * 16, (cy + 1) * 16],
                "protected_bounds": [],
                "neighbor_context": [],
            }
            from .compiler import _building_rooms, _opening_world_segment

            draft_rooms = _building_rooms(
                PlannedBuilding.model_validate(geometry),
                (0, 0, width, depth),
                "interior_draft",
                0,
            )
            doorways = [
                {
                    "block": number,
                    "segment_xy": _opening_world_segment(room, opening),
                    "width": opening.width,
                    "bottom_z": opening.bottom_z,
                    "top_z": opening.top_z,
                }
                for number, room in enumerate(draft_rooms)
                for opening in room.openings
                if opening.bottom_z < 0.2
            ]
            if motif.get("interior_furnishing_style") != "single_box_v2_navigation":
                motif["interior_furnishing_rooms"] = {}
                motif["interior_furnishing_style"] = "single_box_v2_navigation"
                save(
                    self.output / request["world_id"] / "regions" / f"{rx}_{ry}.json",
                    record,
                )
            saved_rooms = motif.setdefault("interior_furnishing_rooms", {})

            def furnished_building(decorations):
                decorated = []
                for number, room in enumerate(geometry["blocks"]):
                    patch = decorations.get(str(number), {})
                    decorated.append(
                        {
                            **room,
                            **{
                                k: v
                                for k, v in patch.items()
                                if k
                                in (
                                    *decoration_fields,
                                    "furnishings",
                                    "upper_furnishings",
                                )
                            },
                        }
                    )
                candidate = PlannedBuilding.model_validate(
                    {
                        **geometry,
                        "blocks": decorated,
                        "furnishing_coordinates": "building",
                    }
                )
                preview = deepcopy(record["plan"])
                preview["motifs"][index]["building"] = candidate.model_dump(mode="json")
                region = Region.model_validate(preview)
                doc, _ = compile_content(
                    test_request,
                    region,
                    {
                        "content": motif["id"],
                        "density": "empty",
                        "layout": region.layouts[0].id,
                    },
                )
                from app.runtime.world_runtime import WorldRuntime
                from .navigation import OutdoorNav

                world = WorldRuntime.from_config(WorldConfig.model_validate(doc))
                nav = OutdoorNav(world, clearance=0.35, height=1.8)
                rooms = [s for s in world.config.spaces if s.kind != "outdoor"]
                origin = [
                    min(p[d] for s in rooms for p in s.floor_polygon) for d in (0, 1)
                ]
                seen = set()
                for space in rooms:
                    for opening in space.openings:
                        if (
                            "window" in opening.id
                            or opening.top_z - opening.bottom_z < 1.8 - 1e-6
                        ):
                            continue
                        first, second = _opening_world_segment(space, opening)
                        key = tuple(
                            sorted(
                                tuple(round(v, 5) for v in point)
                                for point in (first, second)
                            )
                        ) + (round(opening.bottom_z, 5),)
                        if key in seen:
                            continue
                        seen.add(key)
                        length = math.dist(first, second)
                        center = [(a + b) / 2 for a, b in zip(first, second)]
                        normal = [
                            -(second[1] - first[1]) / length,
                            (second[0] - first[0]) / length,
                        ]
                        points = [
                            [center[d] + sign * 0.35 * normal[d] for d in (0, 1)]
                            for sign in (-1, 1)
                        ]
                        grounds = [
                            nav.ground(*point, opening.bottom_z, check_people=False)
                            for point in points
                        ]
                        if all(z is not None for z in grounds) and nav.segment(
                            (*points[0], grounds[0]), (*points[1], grounds[1])
                        ):
                            continue
                        nearby = []
                        for obj in world.config.objects:
                            if obj.category.endswith("_surface"):
                                continue
                            low, high = nav.object_bounds[obj.id]
                            if (
                                math.hypot(
                                    *(
                                        max(
                                            low[d] - center[d], 0.0, center[d] - high[d]
                                        )
                                        for d in (0, 1)
                                    )
                                )
                                > 2
                            ):
                                continue
                            nearby.append(
                                {
                                    "id": obj.id,
                                    "category": obj.category,
                                    "center_building": [
                                        round(obj.center[d] - origin[d], 3)
                                        for d in (0, 1)
                                    ]
                                    + [round(obj.center[2] - opening.bottom_z, 3)],
                                    "center_world": [round(v, 3) for v in obj.center],
                                    "extent": [round(v, 3) for v in obj.extent_local],
                                }
                            )
                        detail = {
                            "room": space.id,
                            "opening": opening.id,
                            "clearance_radius_m": 0.35,
                            "height_m": 1.8,
                            "approach_distance_m": 0.35,
                            "doorway_center_building": [
                                round(center[d] - origin[d], 3) for d in (0, 1)
                            ],
                            "approach_points_building": [
                                [round(point[d] - origin[d], 3) for d in (0, 1)]
                                for point in points
                            ],
                            "approach_ground_z": grounds,
                            "nearby_furnishings": nearby,
                        }
                        raise ValueError(
                            "NPC cannot walk straight through this doorway; keep both approaches clear: "
                            + json.dumps(
                                detail, ensure_ascii=False, separators=(",", ":")
                            )
                        )

                from app.geometry.room import floor_height_at

                entrance, opening = next(
                    (s, o)
                    for s in rooms
                    for o in s.openings
                    if o.id.endswith("_building_door")
                )
                first, second = _opening_world_segment(entrance, opening)
                length = math.dist(first, second)
                normal = [
                    -(second[1] - first[1]) / length,
                    (second[0] - first[0]) / length,
                ]
                start = [
                    (first[d] + second[d]) / 2 + 0.37 * normal[d] for d in (0, 1)
                ] + [opening.bottom_z]
                parents, _ = nav.reachable(start, radius=math.hypot(width, depth) + 2)
                for space in rooms:
                    nodes = [
                        p
                        for p in parents
                        if abs(p[2] - space.floor_z) < 0.1
                        and floor_height_at(space, p[:2]) is not None
                    ]
                    if not nodes:
                        raise ValueError(
                            f"NPC cannot reach room {space.id} from the entrance; keep a continuous person-sized route between its doors"
                        )
                    for obj in world.config.objects:
                        if (
                            obj.relations.contained_in != space.id
                            or obj.category.endswith("_surface")
                        ):
                            continue
                        low, high = nav.object_bounds[obj.id]
                        if (
                            high[2] <= space.floor_z + 0.15
                            or low[2] >= space.floor_z + 1.8
                        ):
                            continue

                        def close_to_object(p):
                            return (
                                math.hypot(
                                    *(
                                        max(low[d] - p[d], 0.0, p[d] - high[d])
                                        for d in (0, 1)
                                    )
                                )
                                <= 1.0
                            )

                        if any(close_to_object(p) for p in nodes):
                            continue
                        accessible = False
                        for distance in (0.37, 0.7, 0.95):
                            for side in range(4):
                                axis = side // 2
                                other = 1 - axis
                                fixed = (
                                    (low[axis] - distance)
                                    if side % 2 == 0
                                    else (high[axis] + distance)
                                )
                                for fraction in (0.15, 0.5, 0.85):
                                    point = [0.0, 0.0, space.floor_z]
                                    point[axis] = float(fixed)
                                    point[other] = float(
                                        low[other]
                                        + fraction * (high[other] - low[other])
                                    )
                                    if (
                                        floor_height_at(space, point[:2]) is None
                                        or nav.ground(*point, check_people=False)
                                        is None
                                    ):
                                        continue
                                    nearest = sorted(
                                        nodes, key=lambda p: math.dist(p[:2], point[:2])
                                    )[:3]
                                    if any(
                                        math.dist(p[:2], point[:2]) <= 1.6
                                        and nav.segment(p, point)
                                        for p in nearest
                                    ):
                                        accessible = True
                                        break
                                if accessible:
                                    break
                            if accessible:
                                break
                        if not accessible:
                            detail = {
                                "room": space.id,
                                "object": obj.category,
                                "center_building": [
                                    round(obj.center[d] - origin[d], 3) for d in (0, 1)
                                ],
                                "extent": list(obj.extent_local),
                                "clearance_radius_m": 0.35,
                                "maximum_reach_m": 1.0,
                                "room_items": [
                                    {
                                        "category": o.category,
                                        "center_building": [
                                            round(o.center[d] - origin[d], 3)
                                            for d in (0, 1)
                                        ],
                                        "extent": list(o.extent_local),
                                    }
                                    for o in world.config.objects
                                    if o.relations.contained_in == space.id
                                    and not o.category.endswith("_surface")
                                ],
                            }
                            raise ValueError(
                                "Furniture cannot be approached from the entrance; rearrange whole objects to leave walking and working space: "
                                + json.dumps(
                                    detail, ensure_ascii=False, separators=(",", ":")
                                )
                            )
                return candidate

            validated_rooms = {}
            for number, room in enumerate(geometry["blocks"]):
                key = str(number)
                cached_error = None
                if key in saved_rooms:
                    try:
                        furnished_building({**validated_rooms, key: saved_rooms[key]})
                    except ValueError as exc:
                        cached_error = (
                            "; ".join(
                                e["msg"].removeprefix("Value error, ")
                                for e in exc.errors()
                            )
                            if hasattr(exc, "errors")
                            else str(exc)
                        )
                        del saved_rooms[key]
                        feedback = motif.setdefault(
                            "interior_room_feedback", {}
                        ).setdefault(key, {})
                        feedback["cached_validation_error"] = cached_error
                        save(
                            self.output
                            / request["world_id"]
                            / "regions"
                            / f"{rx}_{ry}.json",
                            record,
                        )
                    else:
                        validated_rooms[key] = saved_rooms[key]
                        motif.get("interior_room_feedback", {}).pop(key, None)
                        continue
                room_properties = {"block": {"type": "integer", "const": number}}
                room_properties.update(
                    {k: deepcopy(block[k]) for k in decoration_fields}
                )
                room_properties["furnishings"] = {
                    "type": "array",
                    "items": {"$ref": "#/$defs/PlannedFurnishing"},
                    "maxItems": 48,
                }
                if floors == 2:
                    room_properties["upper_furnishings"] = deepcopy(
                        room_properties["furnishings"]
                    )
                furnishing_output = {
                    "type": "object",
                    "properties": room_properties,
                    "required": list(room_properties),
                    "additionalProperties": False,
                    "$defs": {"PlannedFurnishing": furnishing_schema},
                }
                furnishing_state = {
                    "label": motif["label"],
                    "purpose": motif["description"],
                    "floors": floors,
                    "building": {**fixed, "furnishing_coordinates": "building"},
                    "block": number,
                    "room": room,
                    "household_rooms": [
                        {
                            "block": i,
                            "room_type": r["room_type"],
                            "bounds_xy": r["bounds_xy"],
                            "private": r["private"],
                        }
                        for i, r in enumerate(geometry["blocks"])
                    ],
                    "layout": {
                        "source": source,
                        "version": 2 if source == "fixed_layout" else None,
                        "layout_id": layout_id,
                        "usage": usage,
                    },
                    "doorways": doorways,
                    "footprint_rects": footprint,
                    "inspection_feedback": motif.get("interior_room_feedback", {}).get(
                        str(number), {}
                    ),
                    "completed_room_items": [
                        {
                            "block": int(key),
                            "room_type": geometry["blocks"][int(key)]["room_type"],
                            "items": [
                                item["category"] for item in saved["furnishings"]
                            ],
                        }
                        for key, saved in sorted(
                            validated_rooms.items(), key=lambda pair: int(pair[0])
                        )
                    ],
                }
                furnishing_repair_instruction = ""
                previous_error = cached_error or furnishing_state[
                    "inspection_feedback"
                ].get("validation_error")
                if previous_error:
                    furnishing_state["validation_error"] = previous_error
                    if (
                        "previous_furnishings"
                        in furnishing_state["inspection_feedback"]
                    ):
                        furnishing_state["previous_furnishings"] = furnishing_state[
                            "inspection_feedback"
                        ]["previous_furnishings"]
                    furnishing_repair_instruction = (
                        f"First correct block {number} / {room['room_type']}: {previous_error}\n"
                        "Use available_floor_rectangles to resize or relocate items, or remove nonessential items. Use a different layout. "
                        "Keep the room functional with clear circulation.\n"
                    )
                for attempt in range(3):
                    patch = self.ask(
                        "live_region_interior_furnishings",
                        furnishing_repair_instruction + furnishing_instructions,
                        furnishing_state,
                        max_new_tokens=7000,
                        conversation_id=f"world/{request['world_id']}",
                        output_schema=furnishing_output,
                    )
                    try:
                        if patch["block"] != number:
                            raise ValueError(
                                "Return furnishings for the assigned block only"
                            )
                        building = furnished_building({**validated_rooms, key: patch})
                        break
                    except ValueError as exc:
                        error = (
                            "; ".join(
                                e["msg"].removeprefix("Value error, ")
                                for e in exc.errors()
                            )
                            if hasattr(exc, "errors")
                            else str(exc)
                        )
                        furnishing_repair_instruction = (
                            f"First correct block {number} / {room['room_type']}: {error}\n"
                            "Use available_floor_rectangles to resize or relocate items, or remove nonessential items. Use a different layout. "
                            "Change only colors or furnishings of this room. Use building XY coordinates and preserve approved rooms, doors and windows.\n"
                        )
                        furnishing_state.update(
                            previous_furnishings=patch,
                            validation_error=error,
                            repair_instruction=furnishing_repair_instruction,
                        )
                        feedback = motif.setdefault(
                            "interior_room_feedback", {}
                        ).setdefault(key, {})
                        feedback.update(
                            validation_error=error, previous_furnishings=deepcopy(patch)
                        )
                        furnishing_state["inspection_feedback"] = feedback
                        save(
                            self.output
                            / request["world_id"]
                            / "regions"
                            / f"{rx}_{ry}.json",
                            record,
                        )
                        if attempt == 2:
                            raise
                saved_rooms[key] = deepcopy(patch)
                validated_rooms[key] = saved_rooms[key]
                motif.get("interior_room_feedback", {}).pop(key, None)
                save(
                    self.output / request["world_id"] / "regions" / f"{rx}_{ry}.json",
                    record,
                )
            building = furnished_building(validated_rooms)
            motif["building"] = building.model_dump(mode="json")
            motif["interior_design_version"] = 7
            save(
                self.output / request["world_id"] / "regions" / f"{rx}_{ry}.json",
                record,
            )
        record["interior_design_version"] = 7
        record["interior_design_seconds"] = time.perf_counter() - started
        return record

    def region(self, request):
        request = self.opening_request(request)
        cx, cy = request["chunk"]["x"], request["chunk"]["y"]
        rx, ry = region_key(cx, cy)
        root = self.output / request["world_id"]
        path = root / "regions" / f"{rx}_{ry}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["plan"].get("version", 1) == 2 and not record.get(
                "activity_sites_reviewed"
            ):
                record = self.review_sites(record, request["world_id"])
                save(path, record)
            if (
                any(m.get("building") for m in record["plan"]["motifs"])
                and record.get("town_layout_version") != 2
            ):
                record = self.review_town(record, request)
                save(path, record)
            if record.get("landscape_version") != 1:
                record = self.review_landscape(record, request)
                save(path, record)
            if record.get("scatter_placement_version") != 1:
                record = self.review_scattering(record, request)
                save(path, record)
            if (
                record.get("interior_design_version") != 7
                or record.get("asset_box_style_version") != 1
            ):
                record = self.review_interiors(record, request)
                save(path, record)
            return record, True
        seed = request.get("generation_seed", 42)
        opening = request.get("opening")
        samples = [
            {
                "chunk": [x, y],
                "biome": (
                    prompt_opening.surface(opening, x * 16 + 8, y * 16 + 8)["label"]
                    if opening is not None
                    else biome(x * 16 + 8, y * 16 + 8, seed)
                ),
            }
            for x in range(rx * 8, (rx + 1) * 8, 2)
            for y in range(ry * 8 - 4, ry * 8 + 4, 2)
        ]
        neighbors = []
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            p = root / "regions" / f"{rx + dx}_{ry + dy}.json"
            if p.exists():
                neighbor = json.loads(p.read_text())["plan"]
                assets = []
                for a in neighbor["assets"]:
                    shape = DesignAsset.model_validate(a).parts
                    size = [
                        round(
                            max(p[d] + p[d + 3] / 2 for p in shape)
                            - min(p[d] - p[d + 3] / 2 for p in shape),
                            2,
                        )
                        for d in range(3)
                    ]
                    assets.append(
                        {
                            "id": a["id"],
                            "label": a["label"],
                            "size": size,
                            "parts": len(shape),
                        }
                    )
                neighbors.append(
                    {
                        "summary": neighbor["summary"],
                        "assets": assets,
                        "landscape": neighbor.get("landscape", []),
                    }
                )
        used = []
        for p in sorted(
            (root / "regions").glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            for m in json.loads(p.read_text())["plan"]["motifs"]:
                if m.get("building"):
                    b = m["building"]
                    used.append(
                        {
                            "size": b["size"],
                            "height": b["height"],
                            "floors": m.get("floors", 1),
                            "blocks": [v["bounds_xy"] for v in b.get("blocks", [])],
                        }
                    )
            if len(used) >= 6:
                break
        neighboring_houses = self.neighbor_buildings(request)
        state = {
            "region": [rx, ry],
            "seed": seed,
            "theme": request["world_prompt"],
            "physical_samples": samples,
            "neighbor_regions": neighbors,
            "used_buildings": used[:6],
            "town_plots": town_plots(request),
            "neighbor_buildings": neighboring_houses,
        }
        has_town = bool(state["town_plots"])
        constraint = (
            "This region includes a town. Use one-storey rectangular footprints and fixed interior plans."
            if has_town
            else "Set building to null throughout this region. Suit the local outdoor terrain."
        )
        if opening is not None:
            spawn = opening["waypoints_xy_m"][0]
            is_start = region_key(int(spawn[0] // 16), int(spawn[1] // 16)) == (rx, ry)
            ox, oy = rx * 128, ry * 128 - 64
            state.update(
                opening_brief=opening["brief"],
                first_view=opening["first_view"],
                region_origin_xy=[ox, oy],
                spawn_local_xy=[spawn[0] - ox, spawn[1] - oy],
                walking_route_local_xy=[
                    [x - ox, y - oy] for x, y in opening["waypoints_xy_m"]
                ],
                opening_landmarks=[
                    item
                    for key, _, item in prompt_opening.landmarks(opening)
                    if region_key(*key) == (rx, ry)
                ],
                is_start_region=is_start,
            )
            constraint = (
                "Use the requested theme and opening plan. Build where building plots are available. Otherwise set building to null and choose outdoor surfaces and facilities appropriate to the theme. "
                "Place activity_sites in region-local coordinates 0–128 m. Keep facilities off the planned main path."
            )
            if state["opening_landmarks"]:
                constraint += (
                    "The engine places opening_landmarks at their reserved world coordinates. Keep them out of new assets and activity sites. "
                    "Use the spawn_local_xy coordinate frame for activity_sites. "
                    "Keep new facilities and side routes clear of landmarks and the main route."
                )
            if is_start:
                constraint += (
                    " This is the spawn region. Match the opening theme and first_view."
                )
        start = time.perf_counter()
        draft_path = root / "drafts" / f"{rx}_{ry}.json"
        saved = json.loads(draft_path.read_text()) if draft_path.exists() else {}
        previous_seconds = saved.get("seconds", 0)
        if "raw" in saved:
            raw = saved["raw"]
        elif "raw_text" in saved:
            raw = self.ask(
                "live_region_json_repair",
                "Only repair JSON syntax. Preserve all objects and field values. Return the complete valid JSON object, no commentary.",
                {"raw": saved["raw_text"]},
                max_new_tokens=2000,
                conversation_id=f"world/{request['world_id']}",
            )
        else:
            plan_schema = compact_schema(Region.model_json_schema(), has_town)
            if has_town:
                plan_schema["$defs"]["Motif"]["required"].append("layout_usage")
            try:
                raw = self.ask(
                    "live_region",
                    PROMPT
                    + "\nCurrent request: "
                    + constraint
                    + (
                        " Use named object fields for building motifs, buildings, blocks and facades. Set building assets to []. Use motif IDs directly as activity_sites keys."
                        if has_town
                        else ""
                    ),
                    state,
                    max_new_tokens=3600 if has_town else 2800,
                    conversation_id=f"world/{request['world_id']}",
                    output_schema=plan_schema,
                )
            except (ValueError, KeyError) as exc:
                call = getattr(self.planner, "last_call", None)
                if call and call["purpose"] == "live_region":
                    save(
                        draft_path,
                        {
                            "raw_text": call["final"],
                            "error": str(exc),
                            "seconds": time.perf_counter() - start,
                        },
                    )
                raise
        for attempt in range(4):
            try:
                if raw.get("scatter_assets") is None:
                    raise ValueError(
                        "scatter_assets is required: declare asset IDs suitable for random unanchored natural distribution; facilities need purposeful activity_sites"
                    )
                raw = expand_region(raw)
                if opening is not None and not has_town:
                    outdoors = [m for m in raw["motifs"] if not m.get("building")]
                    if len(outdoors) >= 3 and len(outdoors) < len(raw["motifs"]):
                        raw["motifs"] = outdoors
                        valid = {m["id"] for m in outdoors}
                        raw["activity_sites"] = {
                            key: points
                            for key, points in raw.get("activity_sites", {}).items()
                            if key in valid
                        }
                plan = place_town(
                    self.building_sites(parse_region(raw), request),
                    request,
                    [h["bounds"] for h in neighboring_houses],
                    neighboring_houses,
                )
                break
            except ValueError as exc:
                save(
                    root / "drafts" / f"{rx}_{ry}.json",
                    {
                        "raw": raw,
                        "error": str(exc),
                        "attempt": attempt,
                        "seconds": previous_seconds + time.perf_counter() - start,
                    },
                )
                if attempt == 3:
                    raise
                if str(exc).startswith("unsupported asset parts: "):
                    ids = json.loads(str(exc).split(": ", 1)[1])
                    patch = self.repair_asset_support(raw, request, ids)
                elif "unknown activity motif" in str(exc):
                    point = {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0, "maximum": 127.999},
                        "minItems": 2,
                        "maxItems": 2,
                    }
                    sites = {
                        "type": "object",
                        "properties": {
                            m["id"]: {"type": "array", "items": point, "maxItems": 6}
                            for m in raw["motifs"]
                        },
                        "additionalProperties": False,
                    }
                    patch = self.ask(
                        "live_region_sites_repair",
                        "Correct activity_sites only, keyed by motif IDs. Natural trees, shrubs and flowers are assigned through landscape. Give purposeful facilities a site and keep one centre per building. Return activity_sites without changing objects or terrain.",
                        {
                            "motifs": raw["motifs"],
                            "assets": raw["assets"],
                            "activity_sites": raw.get("activity_sites", {}),
                            "town_plots": state["town_plots"],
                        },
                        max_new_tokens=500,
                        conversation_id=f"world/{request['world_id']}",
                        output_schema={
                            "type": "object",
                            "properties": {"activity_sites": sites},
                            "required": ["activity_sites"],
                            "additionalProperties": False,
                        },
                    )
                else:
                    patch = self.ask(
                        "live_region_repair",
                        "Fix invalid geometry or placement. Return only replacement fields or incorrect asset and motif entries. Leave valid plans intact. scatter_assets contains natural objects suitable for random distribution, and landscape references those IDs only. Place facilities and boundaries at purposeful activity sites. "
                        "Return top-level fields directly and preserve version. Parts use [x,y,z,w,d,h], positive sizes and XY within ±6 m. Preserve valid parts. "
                        "Room bounds must be at least 1.6 m on each side. Storey height is 2.6–4.5 m. New buildings use floors:1 and one whole-building block. Include layouts for new regions and return compact JSON.",
                        {
                            "draft": raw,
                            "error": str(exc)[:1500],
                            "town_plots": state["town_plots"],
                        },
                        max_new_tokens=1200,
                        conversation_id=f"world/{request['world_id']}",
                    )
                if isinstance(patch.get("draft"), dict):
                    patch = patch["draft"]
                for key, value in expand_region({**raw, **patch}).items():
                    if key not in patch:
                        continue
                    if key in ("assets", "motifs"):
                        entries = {entry["id"]: entry for entry in raw[key]}
                        for entry in value:
                            prior = entries.get(entry["id"], {})
                            if entry.get("building") and prior.get("building"):
                                entry = {
                                    **entry,
                                    "building": {
                                        **prior["building"],
                                        **entry["building"],
                                    },
                                }
                            entries[entry["id"]] = {**prior, **entry}
                        raw[key] = list(entries.values())
                    else:
                        raw[key] = value
        record = {
            "plan": plan.model_dump(mode="json"),
            "state": state,
            "seconds": previous_seconds + time.perf_counter() - start,
            "model": self.planner.model_name,
            "model_inference": True,
            "activity_sites_reviewed": True,
            "town_layout_version": 2,
        }
        if "landscape" in raw and raw["landscape"]:
            record["landscape_version"] = 1
        else:
            record = self.review_landscape(record, request)
        record = self.review_scattering(record, request)
        record = self.review_interiors(record, request)
        save(path, record)
        return record, False

    def generate(self, request):
        request = self.opening_request(request)
        cx, cy = request["chunk"]["x"], request["chunk"]["y"]
        root = self.output / request["world_id"]
        path = root / "chunks" / f"{cx}_{cy}.json"
        start = time.perf_counter()
        if path.exists():
            cached = json.loads(path.read_text())
            cached["world"] = coarse_world(
                WorldConfig.model_validate(cached["world"])
            ).model_dump(mode="json")
            return {
                **cached,
                "reused_world_chunk": True,
                "seconds": time.perf_counter() - start,
            }
        record, reused = self.region(request)
        region = Region.model_validate(record["plan"])
        states, questions, ctx = questions_for(request, region)
        begin = time.perf_counter()
        model_result = self.ask(
            "live_local_chunk",
            'Choose one exact option ID for each field. Return only {"content":"id","density":"id","layout":"id"}. Follow each question and state.',
            {"states": states, "questions": questions},
            conversation_id=f"world/{request['world_id']}",
        )
        choices = model_result
        decision_seconds = time.perf_counter() - begin
        if set(choices) != set(questions) or any(
            v not in questions[k]["criteria"] for k, v in choices.items()
        ):
            raise ValueError("model returned unknown choices")
        begin = time.perf_counter()
        world, placement = compile_content(request, region, choices)
        compile_seconds = time.perf_counter() - begin
        motif = selected_motif(region, choices["content"])
        content = {
            "region": region.title,
            "content": motif.label,
            "content_id": motif.id,
            "density": choices["density"],
            "layout": choices["layout"],
            "landscape_instances": placement["landscape_placed"],
            "placed_assets": list(
                dict.fromkeys(p["label"] for p in placement["placements"])
            ),
        }
        result = {
            "request": {"x": cx, "y": cy},
            "world": world,
            "region": region.title,
            "region_plan": record["plan"],
            "choices": choices,
            "live_content": content,
            "scatter_placement_version": record["scatter_placement_version"],
            "field_states": states,
            "questions": questions,
            "model_result": model_result,
            "model_inference": True,
            "decision_model": self.planner.model_name,
            "placement": placement,
            "region_reused": reused,
            "region_plan_seconds": record["seconds"],
            "decision_seconds": decision_seconds,
            "compile_seconds": compile_seconds,
            "seconds": time.perf_counter() - start,
            "reused_world_chunk": False,
            "physical_context": ctx,
            "generation_request": request,
        }
        save(path, result)
        return result
