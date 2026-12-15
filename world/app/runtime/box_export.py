"""Camera metadata stored with every recorded frame of visible boxes."""
from dataclasses import asdict
import math

from app.geometry.projection import Intrinsics, render_intrinsics

WIDTH, HEIGHT = 832, 480


def frame_metadata(camera):
    source_size = camera.render_resolution
    original = render_intrinsics(camera)
    sx, sy = WIDTH/source_size[0], HEIGHT/source_size[1]
    intrinsics = Intrinsics(original.fx*sx, original.fy*sy, original.cx*sx, original.cy*sy)
    return dict(width=WIDTH, height=HEIGHT,
                bbox_semantics='visible_pixels_after_depth_test',
                camera=dict(position=camera.position.tolist(), yaw=camera.yaw,
                            pitch=camera.pitch, roll=camera.roll,
                            horizontal_fov_deg=math.degrees(2*math.atan(source_size[0]/(2*original.fx))),
                            viewer_horizontal_fov_deg=camera.horizontal_fov_deg,
                            near=camera.near, far=camera.far,
                            source_render_size=list(source_size), intrinsics=asdict(intrinsics)))
