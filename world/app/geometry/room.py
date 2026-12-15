"""Polygon room wall and opening wireframe derivation."""

import numpy as np
from functools import lru_cache

from app.schema.world import SpaceConfig
from app.utils.math_utils import FloatArray

WorldSegment = tuple[FloatArray, FloatArray]


@lru_cache(maxsize=2048)
def _polygon_data(polygon: tuple[tuple[float, float], ...]):
    vertices = np.asarray(polygon, dtype=np.float64)
    return vertices, vertices.min(axis=0), vertices.max(axis=0)


def point_in_floor_polygon(
    point_xy: FloatArray,
    polygon: list[tuple[float, float]],
    margin: float = 0.0,
) -> bool:
    """Return whether a point is inside a polygon and at least margin from every wall."""
    point = np.asarray(point_xy, dtype=np.float64)[:2]
    vertices, lower, upper = _polygon_data(tuple(polygon))
    if not (lower[0] <= point[0] <= upper[0] and lower[1] <= point[1] <= upper[1]):
        return False
    inside = False
    previous = vertices[-1]
    for current in vertices:
        if (current[1] > point[1]) != (previous[1] > point[1]):
            crossing_x = (previous[0] - current[0]) * (point[1] - current[1]) / (previous[1] - current[1]) + current[0]
            if point[0] < crossing_x:
                inside = not inside
        previous = current
    if not inside:
        return False
    if margin <= 0:
        return True
    for index, start in enumerate(vertices):
        end = vertices[(index + 1) % len(vertices)]
        edge = end - start
        t = float(np.clip(np.dot(point - start, edge) / np.dot(edge, edge), 0.0, 1.0))
        if np.linalg.norm(point - (start + t * edge)) < margin:
            return False
    return True


def _point_on_segment(
    point: FloatArray,
    start: FloatArray,
    end: FloatArray,
    epsilon: float = 1e-7,
) -> bool:
    edge = end - start
    offset = point - start
    cross = edge[0] * offset[1] - edge[1] * offset[0]
    return abs(cross) <= epsilon and float(np.dot(offset, point - end)) <= epsilon


def floor_height_at(space: SpaceConfig, point_xy: FloatArray) -> float | None:
    """Return the flat or linearly sloped walk-surface height at XY."""
    polygon, lower, upper = _polygon_data(tuple(space.floor_polygon))
    x, y = point_xy[:2]
    # Preserve the existing tolerant checks at floor edges and corners.
    if not (lower[0] - 1e-3 <= x <= upper[0] + 1e-3
            and lower[1] - 1e-3 <= y <= upper[1] + 1e-3):
        return None
    point = np.asarray(point_xy, dtype=np.float64)[:2]
    if not (
        point_in_floor_polygon(point, space.floor_polygon)
        or any(_point_on_segment(point, start, polygon[(index + 1) % len(polygon)])
               for index, start in enumerate(polygon))
    ):
        return None
    if space.floor_z_vertices is None:
        return float(space.floor_z)
    heights = np.asarray(space.floor_z_vertices, dtype=np.float64)
    # ponytail: generated floors are convex; replace this fan with ear clipping
    # only if concave sloped floor polygons are introduced.
    for index in range(1, len(polygon) - 1):
        triangle = polygon[[0, index, index + 1]]
        edge_a = triangle[1] - triangle[0]
        edge_b = triangle[2] - triangle[0]
        offset = point - triangle[0]
        denominator = edge_a[0] * edge_b[1] - edge_a[1] * edge_b[0]
        if abs(denominator) <= 1e-12:
            continue
        weight_a = (offset[0] * edge_b[1] - offset[1] * edge_b[0]) / denominator
        weight_b = (edge_a[0] * offset[1] - edge_a[1] * offset[0]) / denominator
        weight_0 = 1.0 - weight_a - weight_b
        if min(weight_0, weight_a, weight_b) >= -1e-7:
            return float(
                weight_0 * heights[0]
                + weight_a * heights[index]
                + weight_b * heights[index + 1]
            )
    return float(space.floor_z)


def floor_surface_vertices(space: SpaceConfig) -> np.ndarray:
    """Return polygon vertices with their walk-surface Z values."""
    heights = space.floor_z_vertices or [space.floor_z] * len(space.floor_polygon)
    return np.asarray(
        [[x, y, heights[index]] for index, (x, y) in enumerate(space.floor_polygon)],
        dtype=np.float64,
    )


def wall_surface_quads(space: SpaceConfig) -> list[np.ndarray]:
    """Return opaque wall quads with hosted opening rectangles removed."""
    quads: list[np.ndarray] = []
    polygon = np.asarray(space.floor_polygon, dtype=np.float64)
    for wall_index, start in enumerate(polygon):
        end = polygon[(wall_index + 1) % len(polygon)]
        edge = end - start
        length = float(np.linalg.norm(edge))
        direction = edge / length
        openings = sorted(
            (opening for opening in space.openings if opening.host_wall_index == wall_index),
            key=lambda opening: opening.offset_along_wall,
        )

        def point(distance: float) -> np.ndarray:
            xy = start + direction * distance
            floor_z = floor_height_at(space, xy)
            return np.asarray([xy[0], xy[1], floor_z if floor_z is not None else space.floor_z])

        def add_panel(begin: float, finish: float, bottom: float | None, top: float) -> None:
            if finish - begin <= 1e-7:
                return
            first, second = point(begin), point(finish)
            low_first = first[2] if bottom is None else bottom
            low_second = second[2] if bottom is None else bottom
            if top <= max(low_first, low_second) + 1e-7:
                return
            quads.append(np.asarray([
                [first[0], first[1], low_first],
                [second[0], second[1], low_second],
                [second[0], second[1], top],
                [first[0], first[1], top],
            ], dtype=np.float64))

        cursor = 0.0
        for opening in openings:
            opening_start = opening.offset_along_wall
            opening_end = opening_start + opening.width
            add_panel(cursor, opening_start, None, space.ceiling_z)
            add_panel(opening_start, opening_end, None, opening.bottom_z)
            add_panel(opening_start, opening_end, opening.top_z, space.ceiling_z)
            cursor = opening_end
        add_panel(cursor, length, None, space.ceiling_z)
    return quads
