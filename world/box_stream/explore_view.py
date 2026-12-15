from base64 import b64encode
from functools import lru_cache
from io import BytesIO
import math

import numpy as np

from app.geometry.obb import obb_world_corners
from app.geometry.room import floor_height_at, floor_surface_vertices, wall_surface_quads
from app.renderer.visible_boxes import render_visible
from app.runtime.world_runtime import WorldRuntime
from app.schema.world import WorldConfig

from .loop import snapshot
from .session import CHUNK_METERS, chunk_at


VIEW_DISTANCE = 55


@lru_cache(maxsize=4)
def local_world(stream, cell, chunks):
    position = [value * CHUNK_METERS for value in cell] + [1.65]
    doc, _ = snapshot(stream, dict(position=position, yaw=0, pitch=-3), chunks)
    return WorldRuntime.from_config(WorldConfig.model_validate(doc))


def local_chunks(stream, position):
    cell = chunk_at(position)
    radius = math.ceil(VIEW_DISTANCE / CHUNK_METERS)
    chunks = frozenset(
        key for key in stream.committed.copy()
        if max(abs(a - b) for a, b in zip(key, cell)) <= radius
    )
    return cell, chunks


def eye_height(runtime, position):
    floors = [z for space in runtime.config.spaces
              if (z := floor_height_at(space, tuple(position[:2]))) is not None]
    return min(floors) + 1.65 if floors else position[2]


@lru_cache(maxsize=4)
def packed_geometry(stream, cell, chunks):
    runtime = local_world(stream, cell, chunks)
    vertices = []

    def add(polygon, color):
        rgb = tuple(channel / 255 for channel in color)
        for i in range(1, len(polygon) - 1):
            for vertex in (polygon[0], polygon[i], polygon[i + 1]):
                vertices.append((*vertex, *rgb))

    for space in runtime.config.spaces:
        floor = floor_surface_vertices(space)
        add(floor, space.floor_color or (45, 75, 47))
        if space.kind != 'outdoor':
            for quad in wall_surface_quads(space):
                add(quad, (168, 158, 140))
            ceiling = floor.copy()
            ceiling[:, 2] = space.ceiling_z
            add(ceiling, (97, 92, 87))

    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    for obj in sorted(runtime.config.objects, key=lambda obj: obj.id):
        corners = obb_world_corners(obj)
        color = (obj.appearance.color if obj.appearance else None) or (180, 190, 160)
        for face, shade in zip(faces, (.65, 1., .78, .86, .78, .86)):
            add(corners[list(face)], [round(channel * shade) for channel in color])

    return b64encode(np.asarray(vertices, dtype='<f4').tobytes()).decode('ascii')


def geometry_view(stream, position, previous_revision):
    cell, chunks = local_chunks(stream, position)
    runtime = local_world(stream, cell, chunks)
    revision = ','.join(f'{x}:{y}' for x, y in sorted(chunks))
    view = dict(eye_height=eye_height(runtime, position))
    if revision != previous_revision:
        view.update(
            revision=revision,
            vertices=packed_geometry(stream, cell, chunks),
            sky_color=runtime.config.sky_color,
            distance=VIEW_DISTANCE,
        )
    return view


def render_view(stream, position, forward, pitch=-3):
    runtime = local_world(stream, *local_chunks(stream, position))
    camera = runtime.initial_camera()
    camera.display_resolution = camera.render_resolution = (416, 240)
    camera.position[:] = position
    camera.position[2] = eye_height(runtime, position)
    camera.yaw = math.degrees(math.atan2(*forward))
    camera.pitch = pitch
    camera.far = VIEW_DISTANCE
    _, view = render_visible(runtime, camera)
    image = BytesIO()
    view["image"].save(image, "JPEG", quality=85)
    return image.getvalue()
