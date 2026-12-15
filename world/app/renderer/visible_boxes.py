"""Visible 2D boxes; reused from outputs/h3_dynamic_20260914/visibility.py.

The live version retains open category names and labels room/ground surfaces.
"""
import numpy as np
from PIL import Image


def is_full_view_box(box):
    x0, y0, x1, y1 = box
    return (x1-x0)*(y1-y0) >= .95


def box_category(category):
    """Simple English box labels; retain the original in source_category."""
    name = category.strip().lower()
    if name.endswith('tree') or name in {'pine', 'oak', 'birch', 'willow', 'palm'}:
        return 'tree'
    for words, label in (
        (('flower',), 'flower'),
        (('bench', 'chair'), 'chair'),
        (('sign',), 'sign'),
        (('well',), 'well'),
        (('rock', 'stone'), 'rock'),
        (('hay',), 'hay'),
        (('bush', 'shrub'), 'bush'),
        (('grass',), 'grass'),
        (('table',), 'table'),
        (('river',), 'river'),
        (('road', 'path'), 'road'),
        (('building', 'house'), 'building'),
        (('fence',), 'fence'),
        (('lamp',), 'lamp'),
        (('bridge',), 'bridge'),
    ):
        if any(word in name for word in words):
            return label
    # Unknown non-English categories remain recoverable in source_category.
    return name if name and name.isascii() else 'object'


def object_records(objects):
    """A compound object's visible parts contribute to one stable 2D box."""
    records,ids,owners=[],{},{}
    for obj in objects:
        identity=obj.instance_id or obj.id
        if identity not in ids:
            ids[identity]=len(records)+1
            records.append(dict(track_id=identity,category=obj.category,source_category=obj.category,source_part_ids=[]))
        owners[obj.id]=ids[identity]
        records[ids[identity]-1]['source_part_ids'].append(obj.id)
    return records,owners


def clip_depth(polygon, plane, keep_greater):
    """Clip a camera-space polygon before perspective division."""
    result = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        a_inside = a[2] >= plane if keep_greater else a[2] <= plane
        b_inside = b[2] >= plane if keep_greater else b[2] <= plane
        if a_inside:
            result.append(a)
        if a_inside != b_inside:
            result.append(a + (b-a) * ((plane-a[2]) / (b[2]-a[2])))
    return np.asarray(result, dtype=np.float64).reshape(-1, 3)


def raster_triangle(vertices, owner, color, intrinsics, depth, instances, rgb):
    """Rasterize pixel centers with perspective-correct depth interpolation."""
    z = vertices[:, 2]
    x = intrinsics.fx * vertices[:, 0] / z + intrinsics.cx
    y = intrinsics.cy - intrinsics.fy * vertices[:, 1] / z
    h, w = depth.shape
    left, right = max(0, int(np.floor(x.min()))), min(w-1, int(np.ceil(x.max())))
    top, bottom = max(0, int(np.floor(y.min()))), min(h-1, int(np.ceil(y.max())))
    if left > right or top > bottom:
        return
    denominator = (y[1]-y[2])*(x[0]-x[2]) + (x[2]-x[1])*(y[0]-y[2])
    if abs(denominator) < 1e-12:
        return
    px = np.arange(left, right+1)[None, :] + .5
    py = np.arange(top, bottom+1)[:, None] + .5
    a = ((y[1]-y[2])*(px-x[2]) + (x[2]-x[1])*(py-y[2])) / denominator
    b = ((y[2]-y[0])*(px-x[2]) + (x[0]-x[2])*(py-y[2])) / denominator
    c = 1-a-b
    inside = (a >= -1e-10) & (b >= -1e-10) & (c >= -1e-10)
    inv_z = a/z[0] + b/z[1] + c/z[2]
    candidate = np.full(a.shape, np.inf)
    np.divide(1., inv_z, out=candidate, where=inside & (inv_z > 0))
    view = depth[top:bottom+1, left:right+1]
    # Coincident road/field faces keep the first stable surface instead of
    # switching owners due to floating-point roundoff across triangles.
    tolerance = 1e-8 + np.where(np.isfinite(view), np.abs(view), 0) * 1e-9
    update = inside & (candidate < view - tolerance)
    view[update] = candidate[update]
    instances[top:bottom+1, left:right+1][update] = owner
    rgb[top:bottom+1, left:right+1][update] = color


def render_visible(world, camera, *, intrinsics=None):
    """Nearest surface wins, including terrain, rooms and dynamic NPC boxes.

    Uses the same floor triangles and doorway-cut wall quads as the viewer.
    OBB faces are opaque, as in the requested coarse-box interactive world.
    """
    from app.geometry.obb import obb_world_corners
    from app.geometry.projection import render_intrinsics
    from app.geometry.transforms import points_world_to_camera
    from app.geometry.room import floor_surface_vertices, wall_surface_quads

    w, h = camera.render_resolution
    intrinsics = intrinsics or render_intrinsics(camera)
    depth = np.full((h, w), np.inf, dtype=np.float64)
    instances = np.zeros((h, w), dtype=np.int32)
    rgb = np.full((h, w, 3), world.config.sky_color or (20, 28, 38), dtype=np.uint8)
    objects = sorted(world.config.objects, key=lambda obj: obj.id)
    records,owners = object_records(objects)
    # Outdoor tiles are one visible ground region, not hundreds of tiny labels.
    ground_owner = len(records) + 1
    records.append(dict(track_id='terrain:'+world.config.id, category='ground', source_category='outdoor'))

    def polygon(vertices, owner, color):
        vertices = points_world_to_camera(np.asarray(vertices), camera)
        vertices = clip_depth(vertices, camera.near, True)
        if len(vertices) < 3:
            return
        vertices = clip_depth(vertices, camera.far, False)
        for i in range(1, len(vertices)-1):
            raster_triangle(vertices[[0, i, i+1]], owner, color, intrinsics, depth, instances, rgb)

    for space in world.config.spaces:
        floor = floor_surface_vertices(space)
        owner = ground_owner
        if space.kind != 'outdoor':
            owner = len(records) + 1
            records.append(dict(track_id='room:'+space.id, category='building', source_category=space.kind))
        # Match the viewer's floor triangle fan, including sloped vertices.
        for i in range(1, len(floor)-1):
            polygon(floor[[0, i, i+1]], owner, space.floor_color or (45, 75, 47))
        if space.kind != 'outdoor':
            for quad in wall_surface_quads(space):
                polygon(quad, owner, (168, 158, 140))
            ceiling = floor.copy()
            ceiling[:, 2] = space.ceiling_z
            for i in range(1, len(ceiling)-1):
                polygon(ceiling[[0, i, i+1]], owner, (97, 92, 87))
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    for obj in objects:
        owner=owners[obj.id]
        if obj.mesh_asset is not None:
            raise ValueError('This exporter requires coarse-box geometry, not textured meshes')
        corners = obb_world_corners(obj)
        for face_index, face in enumerate(faces):
            shade = [.65, 1., .78, .86, .78, .86][face_index]
            base_color = (obj.appearance.color if obj.appearance is not None else None) or (180, 190, 160)
            color = np.round(np.asarray(base_color) * shade).astype(np.uint8)
            polygon(corners[list(face)], owner, color)

    visible = records_from_instances(records, instances)
    return visible, dict(image=Image.fromarray(rgb), instance_ids=instances, depth=depth,
                         object_ids=[record['track_id'] for record in records])


def records_from_instances(records, instances):
    """Shared visible-pixel bounds for CPU export and the live GPU ID pass."""
    h, w = instances.shape
    # Aggregate the true visible pixels; even a single visible pixel is retained.
    ys, xs = np.nonzero(instances)
    owners = instances[ys, xs]
    count = len(records) + 1
    minimum_x, minimum_y = np.full(count, w), np.full(count, h)
    maximum_x, maximum_y = np.full(count, -1), np.full(count, -1)
    np.minimum.at(minimum_x, owners, xs)
    np.minimum.at(minimum_y, owners, ys)
    np.maximum.at(maximum_x, owners, xs)
    np.maximum.at(maximum_y, owners, ys)
    counts = np.bincount(owners, minlength=count)
    visible = []
    for owner in np.flatnonzero(counts[1:]) + 1:
        # Room surfaces still occlude objects, but their combined owner is not
        # one physical object or an individually projected wall/floor surface.
        if records[owner-1]['track_id'].startswith('room:'):
            continue
        # H3 training uses inclusive pixel min/max divided by width/height - 1.
        box = [minimum_x[owner]/(w-1), minimum_y[owner]/(h-1),
               maximum_x[owner]/(w-1), maximum_y[owner]/(h-1)]
        # A single pixel column/row has its actual pixel extent, not zero area.
        if minimum_x[owner] == maximum_x[owner]:
            box[0], box[2] = minimum_x[owner]/w, (maximum_x[owner]+1)/w
        if minimum_y[owner] == maximum_y[owner]:
            box[1], box[3] = minimum_y[owner]/h, (maximum_y[owner]+1)/h
        # Broad background surfaces stay in the world, not in full-view object conditions.
        if is_full_view_box(box):
            continue
        visible.append(dict(records[owner-1], category=box_category(records[owner-1]['category']), xyxy=box,
                            visible_pixels=int(counts[owner])))
    return visible
