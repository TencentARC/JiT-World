from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def rectangles_overlap(a, b, tolerance=0.0) -> bool:
    return (
        min(a[2], b[2]) - max(a[0], b[0]) > -tolerance
        and min(a[3], b[3]) - max(a[1], b[1]) > -tolerance
    )


def vegetation_boxes(
    plan: dict[str, Any], bounds: list[float], seed: int
) -> list[dict[str, Any]]:
    """Sample entire semantic zones, then select this chunk; no repeated chunk anchors."""
    result = []
    for zone_index, zone in enumerate(plan["zones"]):
        spec = zone.get("vegetation")
        if not spec:
            continue
        a, b, c, d = zone["bounds_xy"]
        identity = json.dumps([seed, zone], sort_keys=True)
        rng = random.Random(
            int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big")
        )
        count = round((c - a) * (d - b) * spec["density_per_100m2"] / 100)
        accepted = []

        for _ in range(count * 12):
            extent = [v * rng.uniform(0.85, 1.15) for v in spec["extent"]]
            x, y = rng.uniform(a, c), rng.uniform(b, d)
            footprint = [
                x - extent[0] / 2,
                y - extent[1] / 2,
                x + extent[0] / 2,
                y + extent[1] / 2,
            ]
            if not (
                a <= footprint[0]
                and b <= footprint[1]
                and footprint[2] <= c
                and footprint[3] <= d
            ):
                continue
            if any(
                rectangles_overlap(footprint, previous[0], tolerance=0.35)
                for previous in accepted
            ):
                continue
            accepted.append((footprint, x, y, extent))
            if len(accepted) >= count:
                break
        for index, (footprint, x, y, extent) in enumerate(accepted):
            if (
                bounds[0] <= footprint[0]
                and bounds[1] <= footprint[1]
                and footprint[2] <= bounds[2]
                and footprint[3] <= bounds[3]
            ):
                result.append(
                    {
                        "id": f"vegetation_{zone_index}_{index}",
                        "category": spec["category"],
                        "center_xy": [x, y],
                        "extent": extent,
                        "bounds_xy": footprint,
                    }
                )
    return result


def route_boxes(plan: dict[str, Any], bounds: list[float]) -> list[dict[str, Any]]:
    """Clip globally planned corridors to a loading chunk, without replanning exits."""
    x0, y0, x1, y1 = bounds
    boxes = []
    for route in plan["routes"]:
        half = route["width"] / 2
        for index, (a, b) in enumerate(zip(route["points"], route["points"][1:])):
            low_x, high_x = (
                max(x0, min(a[0], b[0]) - half),
                min(x1, max(a[0], b[0]) + half),
            )
            low_y, high_y = (
                max(y0, min(a[1], b[1]) - half),
                min(y1, max(a[1], b[1]) + half),
            )
            if high_x > low_x and high_y > low_y:
                boxes.append(
                    {
                        "id": route["id"],
                        "segment": index,
                        "kind": route["kind"],
                        "bounds_xy": [low_x, low_y, high_x, high_y],
                    }
                )
    return boxes
