from collections import deque
import math

import numpy as np

from app.geometry.obb import obb_world_corners
from app.geometry.room import floor_height_at, wall_surface_quads


class OutdoorNav:
    """Walk loaded floors through real openings, preserving the floor level."""

    def __init__(
        self,
        world,
        ignore=None,
        clearance=0.35,
        height=1.8,
        people=(),
        spacing=0.9,
        ignored_objects=(),
    ):
        self.world = world
        self.clearance = clearance
        self.height = height
        self.people = people
        self.spacing = spacing
        self.floors = {}
        self.boxes = {}
        self.walls = {}
        self.doors = {}
        self.objects = world.config.objects
        self.cache = {}
        self.ignore = ignore
        self.ignored_objects = set(ignored_objects)
        self.indexed_ignored_objects = frozenset(self.ignored_objects)
        self.indexed_objects = {}
        self.object_bounds = {}

        def cells(lo, hi):
            for x in range(math.floor(lo[0] / 4), math.floor(hi[0] / 4) + 1):
                for y in range(math.floor(lo[1] / 4), math.floor(hi[1] / 4) + 1):
                    yield x, y

        for space in world.config.spaces:
            xy = np.asarray(space.floor_polygon)
            for key in cells(xy.min(axis=0), xy.max(axis=0)):
                self.floors.setdefault(key, []).append(space)
            if space.kind == "outdoor":
                continue
            for quad in wall_surface_quads(space):
                first, second = quad[0], quad[1]
                edge = second[:2] - first[:2]
                panel = (first, second, edge, float(edge @ edge), float(quad[2, 2]))
                for key in cells(
                    quad[:, :2].min(axis=0) - clearance,
                    quad[:, :2].max(axis=0) + clearance,
                ):
                    self.walls.setdefault(key, []).append(panel)
            for opening in space.openings:
                first = xy[opening.host_wall_index]
                edge = xy[(opening.host_wall_index + 1) % len(xy)] - first
                direction = edge / np.linalg.norm(edge)
                center = first + direction * (
                    opening.offset_along_wall + opening.width / 2
                )
                normal = np.asarray([-direction[1], direction[0]])

                for offset in (-1.0, -clearance - 0.02, 0.0, clearance + 0.02, 1.0):
                    point = tuple(center + normal * offset)
                    for key in cells(np.asarray(point) - 1.6, np.asarray(point) + 1.6):
                        self.doors.setdefault(key, set()).add(point)
        for obj in self.objects:
            if obj.id == ignore or obj.id in self.ignored_objects:
                continue
            corners = obb_world_corners(obj)
            lo = corners.min(axis=0)
            hi = corners.max(axis=0)
            bounds = (lo, hi)
            self.object_bounds[obj.id] = bounds
            self.indexed_objects[obj.id] = obj
            for key in cells(lo[:2] - clearance, hi[:2] + clearance):
                self.boxes.setdefault(key, []).append(bounds)

    def ground(self, x, y, z=None, *, check_people=True):
        key = (
            round(float(x), 3),
            round(float(y), 3),
            None if z is None else round(float(z), 3),
            check_people,
        )
        if key in self.cache:
            return self.cache[key]
        heights = []
        r = self.clearance
        for dx, dy in ((0, 0), (-r, -r), (-r, r), (r, -r), (r, r)):
            px, py = x + dx, y + dy
            candidates = [
                h
                for space in self.floors.get(
                    (math.floor(px / 4), math.floor(py / 4)), []
                )
                if (h := floor_height_at(space, (px, py))) is not None
                and h + self.height <= space.ceiling_z + 0.01
            ]
            if not candidates:
                break
            reference = (
                z if z is not None else (heights[0] if heights else min(candidates))
            )
            heights.append(min(candidates, key=lambda h: abs(h - reference)))
        value = (
            heights[0]
            if len(heights) == 5 and max(heights) - min(heights) <= 0.65
            else None
        )
        cell = (math.floor(x / 4), math.floor(y / 4))
        if (
            value is not None
            and check_people
            and any(
                abs(p[2] - value) < self.height
                and math.dist((x, y), p[:2]) < self.spacing
                for p in self.people
            )
        ):
            value = None
        if value is not None:
            for lo, hi in self.boxes.get(cell, []):
                if (
                    lo[0] - r < x < hi[0] + r
                    and lo[1] - r < y < hi[1] + r
                    and hi[2] > value + 0.15
                    and lo[2] < value + self.height
                ):
                    value = None
                    break
        if value is not None:
            for first, second, edge, length2, top in self.walls.get(cell, []):
                t = max(
                    0.0,
                    min(
                        1.0,
                        ((x - first[0]) * edge[0] + (y - first[1]) * edge[1]) / length2,
                    ),
                )
                bottom = first[2] + t * (second[2] - first[2])
                if (
                    top > value + 0.15
                    and bottom < value + self.height - 0.01
                    and math.hypot(
                        x - first[0] - t * edge[0], y - first[1] - t * edge[1]
                    )
                    < r - 1e-6
                ):
                    value = None
                    break
        if len(self.cache) > 12000:
            self.cache.clear()
        self.cache[key] = value
        return value

    def segment(self, a, b):
        steps = max(1, math.ceil(math.dist(a[:2], b[:2]) / 0.25))
        last = self.ground(*a[:2], a[2] if len(a) > 2 else None, check_people=False)
        if last is None:
            return False
        distances = [
            math.dist(a[:2], p[:2]) if abs(p[2] - last) < self.height else float("inf")
            for p in self.people
        ]
        for i in range(1, steps + 1):
            t = i / steps
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t
            z = self.ground(x, y, last, check_people=False)
            if z is None or abs(z - last) > 0.25:
                return False
            current = [
                math.dist((x, y), p[:2])
                if abs(p[2] - z) < self.height
                else float("inf")
                for p in self.people
            ]
            if any(
                d + 1e-6 < min(self.spacing, old) for d, old in zip(current, distances)
            ):
                return False
            distances = current
            last = z
        return len(b) < 3 or abs(last - b[2]) < 0.08

    def reachable(self, position, radius=10):
        xy = tuple(round(v) for v in position[:2])
        z = self.ground(*xy, position[2], check_people=False)
        start = (*xy, round(z, 4)) if z is not None else None
        if start is None or not self.segment(position, start):
            z = self.ground(*position[:2], position[2], check_people=False)
            if z is None:
                return {}, None
            start = (*position[:2], round(z, 4))
        parents = {start: None}
        queue = deque([start])
        while queue:
            p = queue.popleft()
            neighbors = {
                (round(p[0]) + dx, round(p[1]) + dy)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0))
            }
            cell = (math.floor(p[0] / 4), math.floor(p[1] / 4))
            neighbors.update(
                q for q in self.doors.get(cell, ()) if math.dist(q, p[:2]) <= 1.6
            )
            if any(
                space.kind != "outdoor" and abs(space.floor_z - p[2]) < self.height
                for space in self.floors.get(cell, ())
            ):
                seen = set()
                margin = self.clearance + 0.02
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for bounds in self.boxes.get((cell[0] + dx, cell[1] + dy), ()):
                            if id(bounds) in seen:
                                continue
                            seen.add(id(bounds))
                            lo, hi = bounds
                            if hi[2] <= p[2] + 0.15 or lo[2] >= p[2] + self.height:
                                continue
                            for x in (float(lo[0] - margin), float(hi[0] + margin)):
                                for y in (float(lo[1] - margin), float(hi[1] + margin)):
                                    if math.dist((x, y), p[:2]) <= 1.6:
                                        neighbors.add((x, y))
            for xy in sorted(neighbors):
                if math.dist(xy, start[:2]) > radius:
                    continue
                z = self.ground(*xy, p[2], check_people=False)
                if z is None:
                    continue
                q = (*xy, round(z, 4))
                if q not in parents and self.segment(p, q):
                    parents[q] = p
                    queue.append(q)
        return parents, start
