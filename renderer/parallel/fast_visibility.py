import numpy as np
from numba import njit


@njit(cache=True)
def raster(vertices, owner, color, fx, fy, cx, cy, depth, instances, rgb):
    z = vertices[:, 2]
    x = fx * vertices[:, 0] / z + cx
    y = cy - fy * vertices[:, 1] / z
    h, w = depth.shape
    left, right = max(0, int(np.floor(x.min()))), min(w - 1, int(np.ceil(x.max())))
    top, bottom = max(0, int(np.floor(y.min()))), min(h - 1, int(np.ceil(y.max())))
    denominator = (y[1]-y[2])*(x[0]-x[2]) + (x[2]-x[1])*(y[0]-y[2])
    if left > right or top > bottom or abs(denominator) < 1e-12:
        return
    for iy in range(top, bottom + 1):
        for ix in range(left, right + 1):
            px, py = ix + .5, iy + .5
            a = ((y[1]-y[2])*(px-x[2]) + (x[2]-x[1])*(py-y[2])) / denominator
            b = ((y[2]-y[0])*(px-x[2]) + (x[0]-x[2])*(py-y[2])) / denominator
            c = 1-a-b
            if a < -1e-10 or b < -1e-10 or c < -1e-10:
                continue
            inv_z = a/z[0] + b/z[1] + c/z[2]
            if inv_z <= 0:
                continue
            candidate = 1/inv_z
            old = depth[iy, ix]
            tolerance = 1e-8 + (abs(old) if np.isfinite(old) else 0.) * 1e-9
            if candidate < old - tolerance:
                depth[iy, ix] = candidate
                instances[iy, ix] = owner
                for channel in range(3):
                    rgb[iy, ix, channel] = color[channel]


@njit(cache=True)
def bounds(instances, count):
    h, w = instances.shape
    x0, y0 = np.full(count, w), np.full(count, h)
    x1, y1 = np.full(count, -1), np.full(count, -1)
    counts = np.zeros(count, np.int64)
    for y in range(h):
        for x in range(w):
            owner = instances[y, x]
            if owner:
                x0[owner] = min(x0[owner], x)
                y0[owner] = min(y0[owner], y)
                x1[owner] = max(x1[owner], x)
                y1[owner] = max(y1[owner], y)
                counts[owner] += 1
    return x0, y0, x1, y1, counts


def install():
    from app.renderer import visible_boxes as module
    old_raster, old_records = module.raster_triangle, module.records_from_instances

    def raster_triangle(vertices, owner, color, intrinsics, depth, instances, rgb):
        raster(vertices, owner, np.asarray(color, dtype=np.uint8), intrinsics.fx, intrinsics.fy,
               intrinsics.cx, intrinsics.cy, depth, instances, rgb)

    def records_from_instances(records, instances):
        h, w = instances.shape
        x0, y0, x1, y1, counts = bounds(instances, len(records) + 1)
        visible = []
        for owner in np.flatnonzero(counts[1:]) + 1:
            record = records[owner-1]
            if record['track_id'].startswith('room:'):
                continue
            box = [x0[owner]/(w-1), y0[owner]/(h-1), x1[owner]/(w-1), y1[owner]/(h-1)]
            if x0[owner] == x1[owner]:
                box[0], box[2] = x0[owner]/w, (x1[owner]+1)/w
            if y0[owner] == y1[owner]:
                box[1], box[3] = y0[owner]/h, (y1[owner]+1)/h
            if not module.is_full_view_box(box):
                visible.append(dict(record, category=module.box_category(record['category']),
                                    xyxy=box, visible_pixels=int(counts[owner])))
        return visible

    raster(np.array([[-1., -1., 2.], [1., -1., 2.], [0., 1., 2.]]), 1, np.ones(3, np.uint8),
           8., 8., 8., 8., np.full((16,16), np.inf), np.zeros((16,16), np.int32), np.zeros((16,16,3), np.uint8))
    bounds(np.zeros((16,16), np.int32), 2)
    module.raster_triangle, module.records_from_instances = raster_triangle, records_from_instances

    def restore():
        module.raster_triangle, module.records_from_instances = old_raster, old_records

    return restore
