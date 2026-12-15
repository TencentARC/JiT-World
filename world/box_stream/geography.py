import math

from .geometry import route_boxes


def smooth(v):
    v = max(0.0, min(1.0, v))
    return v * v * (3 - 2 * v)


def river(y, seed):
    return -96 + 0.28 * y + 18 * math.sin(y / 112 + (seed - 42) * 0.17)


def coast(y, seed):
    return 608 + 48 * math.sin(y / 180 + (seed - 42) * 0.11)


def town_center(x, y):
    return round(x / 384) * 384, round(y / 384) * 384


def town_distance(x, y):
    a, b = town_center(x, y)
    return max(abs(x - a), abs(y - b))


def river_distance(x, y, seed):

    return abs(x - river(y, seed)) - 7


def height(x, y, seed=42):
    ridge = 24 * max(0.0, math.cos((x + 224 + (seed - 42) * 7) * math.tau / 384)) ** 2
    ridge *= 0.72 + 0.28 * math.cos(y / 210) ** 2
    rolling = 2 * (math.sin(x / 97 + y / 173) ** 2)
    bank = smooth(river_distance(x, y, seed) / 40)
    shore = smooth((coast(y, seed) - x) / 48)
    flat = smooth((town_distance(x, y) - 48) / 32)
    return 0.35 + (ridge + rolling) * bank * shore * flat


def biome(x, y, seed=42):
    if x >= coast(y, seed):
        return "sea"
    if river_distance(x, y, seed) < 0:
        return "river"
    if coast(y, seed) - x < 32:
        return "coast"
    if river_distance(x, y, seed) < 28:
        return "riverbank"
    if town_distance(x, y) < 48:
        return "town"
    if height(x, y, seed) > 11:
        return "mountain"
    return "woodland" if math.sin(x / 150) + math.cos(y / 180) > 0.2 else "meadow"


def road_boxes(cx, cy):
    x0, y0 = cx * 16, cy * 16
    spacing = 32 if town_distance(x0 + 8, y0 + 8) < 64 else 128
    paths = []
    for axis, lo in enumerate((x0, y0)):
        for k in range(
            math.floor((lo - 2) / spacing), math.ceil((lo + 18) / spacing) + 1
        ):
            value = k * spacing
            points = (
                [[value, y0 - 2], [value, y0 + 18]]
                if axis == 0
                else [[x0 - 2, value], [x0 + 18, value]]
            )
            paths.append(
                {
                    "id": f"geo_road_{axis}_{k}",
                    "kind": "road",
                    "width": 4,
                    "points": points,
                }
            )
    return route_boxes({"routes": paths}, [x0, y0, x0 + 16, y0 + 16])


def clip(poly, fn):
    """Clip a convex ground polygon against one linear half-plane."""
    out = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        fa, fb = fn(*a), fn(*b)
        if fa >= -1e-9:
            out.append(a)
        if (fa < 0) != (fb < 0):
            t = fa / (fa - fb)
            out.append([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])])
    clean = []
    for p in out:
        if not clean or math.dist(p, clean[-1]) > 1e-7:
            clean.append(p)
    if len(clean) > 1 and math.dist(clean[0], clean[-1]) < 1e-7:
        clean.pop()
    return (
        clean
        if len(clean) >= 3
        and abs(
            sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(clean, clean[1:] + clean[:1]))
        )
        > 1e-7
        else []
    )


def terrain(cx, cy, seed, camera):
    prefix = f"g{cx}_{cy}"
    x0, y0 = cx * 16, cy * 16
    doc = {
        "id": prefix,
        "coordinate_system": {"handedness": "right", "up_axis": "z", "unit": "meter"},
        "camera_start": camera,
        "spaces": [],
        "objects": [],
    }
    roads = road_boxes(cx, cy)
    xs = {x0, x0 + 8, x0 + 16}
    ys = {y0, y0 + 8, y0 + 16}

    for cuts, lo in ((xs, x0), (ys, y0)):
        for k in range(math.floor(lo / 32) - 1, math.ceil((lo + 16) / 32) + 1):
            cuts.update(v for v in (k * 32 - 2, k * 32 + 2) if lo < v < lo + 16)
    xs = sorted(xs)
    ys = sorted(ys)

    def surface(poly, bridge=False, path=False):
        if not poly:
            return
        mx = sum(p[0] for p in poly) / len(poly)
        my = sum(p[1] for p in poly) / len(poly)
        z = [0.35 if bridge else height(x, y, seed) for x, y in poly]
        kind = biome(mx, my, seed)
        color = (
            (165, 127, 78)
            if bridge
            else (174, 153, 107)
            if path
            else {
                "coast": (207, 190, 133),
                "riverbank": (109, 139, 78),
                "mountain": (131, 133, 108),
                "woodland": (65, 107, 60),
                "meadow": (112, 142, 69),
                "town": (122, 149, 82),
            }.get(kind, (98, 132, 74))
        )
        doc["spaces"].append(
            {
                "id": prefix
                + f"_{'bridge' if bridge else 'ground'}_{len(doc['spaces'])}",
                "kind": "outdoor",
                "floor_polygon": poly,
                "floor_z": min(z),
                "floor_z_vertices": z,
                "floor_color": color,
                "ceiling_z": max(z) + 24,
                "openings": [],
            }
        )

    def water(poly, label):
        if not poly:
            return
        lo = [min(p[i] for p in poly) for i in (0, 1)]
        hi = [max(p[i] for p in poly) for i in (0, 1)]
        doc["objects"].append(
            {
                "id": prefix + f"_water_{len(doc['objects'])}",
                "category": label + "_surface",
                "center": [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, -0.08],
                "extent_local": [hi[0] - lo[0], hi[1] - lo[1], 0.1],
                "appearance": {
                    "color": (57, 117, 150) if label == "river" else (41, 97, 139)
                },
                "relations": {},
            }
        )

    for a, b in zip(xs, xs[1:]):
        for c, d in zip(ys, ys[1:]):
            poly = [[a, c], [b, c], [b, d], [a, d]]

            row = math.floor(((c + d) / 2) / 8) * 8

            def line(fn, y):
                return (
                    fn(row, seed) + (fn(row + 8, seed) - fn(row, seed)) * (y - row) / 8
                )

            shore = lambda x, y: line(coast, y) - x
            land = clip(poly, shore)
            water(clip(poly, lambda x, y: -shore(x, y)), "sea")
            if not land:
                continue
            left = clip(land, lambda x, y: line(river, y) - 7 - x)
            right = clip(land, lambda x, y: x - line(river, y) - 7)
            wet = clip(
                clip(land, lambda x, y: x - line(river, y) + 7),
                lambda x, y: line(river, y) + 7 - x,
            )
            path = any(
                r["bounds_xy"][0] - 1e-8 <= (a + b) / 2 <= r["bounds_xy"][2] + 1e-8
                and r["bounds_xy"][1] - 1e-8 <= (c + d) / 2 <= r["bounds_xy"][3] + 1e-8
                for r in roads
            )
            surface(left, path=path)
            surface(right, path=path)
            water(wet, "river")
            if path:
                surface(wet, bridge=True, path=True)
    return doc, roads
