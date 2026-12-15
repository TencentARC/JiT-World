import json
import math
import os
import time

import numpy as np
from pydantic import BaseModel, Field, FiniteFloat, model_validator

from app.geometry.room import floor_height_at
from app.renderer.visible_boxes import render_visible
from app.runtime.box_export import frame_metadata
from app.runtime.world_runtime import WorldRuntime
from app.schema.world import WorldConfig
from jit_world import opening_prompt

from .assets import coarse_world
from .design import clip_polygon, polygon_bounds, rect_polygon
from .exploration import LiveExplorer
from .geometry import write_json
from .opening import plan_opening
from .planner import Planner
from .session import CHUNK_METERS, ChunkStream, chunk_at, nearby_chunks


def read(path):
    return json.loads(path.read_text())


def planner_for(directory):
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY for world construction")
    return Planner(
        key,
        directory / "api",
        os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
    )


def forward(yaw):
    return [math.sin(math.radians(yaw)), math.cos(math.radians(yaw))]


def visible_chunks(position, yaw, distance=26):
    x, y = position[:2]
    heading = math.radians(yaw)
    points = [(x, y)]
    for radius in range(2, distance + 1, 2):
        for delta in range(-38, 39, 4):
            angle = heading + math.radians(delta)
            points.append((x + radius * math.sin(angle), y + radius * math.cos(angle)))
    return {chunk_at(point) for point in points}


def camera_document(pose):
    return dict(
        position=pose["position"],
        orientation=dict(yaw=pose["yaw"], pitch=pose["pitch"], roll=0),
        horizontal_fov_deg=73,
        display_resolution=[832, 480],
        render_resolution=[832, 480],
        near=0.05,
        far=37,
    )


def opening_view_chunks(pose):
    view = camera_document(pose)
    x, y = pose["position"][:2]
    fx, fy = forward(pose["yaw"])
    width, height = view["render_resolution"]
    pitch = math.radians(pose["pitch"])
    far = view["far"]
    half_width = far * math.tan(math.radians(view["horizontal_fov_deg"] / 2))
    depth_center = far * math.cos(pitch)
    depth_margin = half_width * (height / width) * abs(math.sin(pitch))
    near_edge, far_edge = depth_center - depth_margin, depth_center + depth_margin
    polygon = [(x, y)] + [
        (x + fx * depth + fy * side, y + fy * depth - fx * side)
        for depth, side in (
            (near_edge, -half_width),
            (far_edge, -half_width),
            (far_edge, half_width),
            (near_edge, half_width),
        )
    ]
    a, b, c, d = polygon_bounds(polygon)
    x0, y0 = chunk_at((a, b))
    x1, y1 = chunk_at((c, d))
    size = CHUNK_METERS
    return {
        (cx, cy)
        for cx in range(x0, x1 + 1)
        for cy in range(y0, y1 + 1)
        if clip_polygon(
            polygon,
            rect_polygon((cx * size, cy * size, (cx + 1) * size, (cy + 1) * size)),
        )
    }


def snapshot(stream, pose, required=()):
    x, y = chunk_at(pose["position"])
    available = stream.committed.copy()
    local = {key for key in available if max(abs(key[0] - x), abs(key[1] - y)) <= 3}
    keys = sorted(local | (available & set(required)))
    spaces, objects = {}, {}
    for key in keys:
        world = stream.get(key)["world"]
        spaces.update((space["id"], space) for space in world["spaces"])
        objects.update((obj["id"], obj) for obj in world["objects"])
    doc = dict(
        id=stream.world["world_id"],
        coordinate_system=dict(handedness="right", up_axis="z", unit="meter"),
        camera_start=camera_document(pose),
        spaces=list(spaces.values()),
        objects=list(objects.values()),
        sky_color=[145, 179, 209],
    )
    return coarse_world(WorldConfig.model_validate(doc)).model_dump(mode="json"), keys


def prepare(root, description, blocks, opening_path=None):
    root.mkdir(parents=True, exist_ok=False)
    planner = planner_for(root)
    world = dict(world_id="exploration", world_prompt=description, generation_seed=42)
    scene = dict(
        id=world["world_id"], world_prompt=description, route={"distance_m": 48}
    )
    if opening_path is None:
        opening = plan_opening(planner, scene, 42)
    else:
        from .opening import Opening

        opening = Opening.model_validate(read(opening_path)).model_dump(mode="json")
    explorer = LiveExplorer(planner, root / "worlds")
    write_json(explorer.output / world["world_id"] / "opening.json", opening)
    start, second = opening["waypoints_xy_m"][:2]
    yaw = math.degrees(math.atan2(second[0] - start[0], second[1] - start[1]))
    pose = dict(position=[*start, 1.65], yaw=yaw, pitch=-3)
    stream = ChunkStream(explorer, world, opening_view=opening_view_chunks(pose))
    try:
        deadline = time.monotonic() + 150
        stream.frontier(pose["position"], forward(yaw))
        while not stream.status()["startup_ready"]:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Opening chunks not ready: {stream.status()}")
            time.sleep(0.25)
        doc, chunks = snapshot(stream, pose, stream.starting_chunks)
        runtime = WorldRuntime.from_config(WorldConfig.model_validate(doc))
        grounds = [
            z
            for space in runtime.config.spaces
            if (z := floor_height_at(space, tuple(start))) is not None
        ]
        if grounds:
            pose["position"][2] = min(grounds) + 1.65
            doc["camera_start"] = camera_document(pose)
        runtime = WorldRuntime.from_config(WorldConfig.model_validate(doc))
        objects, view = render_visible(runtime, runtime.initial_camera())
        if not any(not obj["track_id"].startswith("terrain:") for obj in objects):
            raise ValueError("The opening view contains no visible objects")
        view["image"].save(root / "guide.png")
        descriptions = {o["track_id"]: o["source_category"] for o in objects}
        text = opening_prompt(description, objects, descriptions)
        (root / "reference_prompt.txt").write_text(text)
        write_json(root / "opening-world.json", doc)
        write_json(root / "opening-boxes.json", objects)
        write_json(
            root / "session.json",
            dict(world=world, pose=pose, blocks=blocks, opening_chunks=chunks),
        )
        print(
            f"Opening ready with {len(objects)} visible tracks in {len(chunks)} committed chunks.",
            flush=True,
        )
    finally:
        stream.close()


class Motion(BaseModel):
    forward_m: FiniteFloat = 0
    strafe_m: FiniteFloat = 0
    yaw_delta: FiniteFloat = Field(default=0, ge=-45, le=45)
    pitch_delta: FiniteFloat = Field(default=0, ge=-45, le=45)

    @model_validator(mode="after")
    def check_distance(self):
        if math.hypot(self.forward_m, self.strafe_m) > 1.4:
            raise ValueError("Move up to 1.4 m per block")
        return self


def wait_json(path):
    while not path.is_file():
        time.sleep(0.05)
    return read(path)


class WorldProducer:
    def __init__(self, root):
        self.root = root
        self.session = read(root / "session.json")
        self.pose = self.session["pose"]
        self.opening = read(root / "opening-world.json")
        self.visible = {box["track_id"] for box in read(root / "opening-boxes.json")}
        self.keys = {tuple(key) for key in self.session["opening_chunks"]}
        opening_required = opening_view_chunks(self.pose) | nearby_chunks(
            self.pose["position"]
        )
        if not opening_required <= self.keys:
            raise ValueError(
                "Prepare a new session and first frame with the complete opening area"
            )
        self.stream = ChunkStream(
            LiveExplorer(planner_for(root), root / "worlds"), self.session["world"]
        )

    def block(self, index, action):
        start = self.pose
        motion = Motion.model_validate(action)
        yaw = start["yaw"] + motion.yaw_delta
        pitch = max(-75, min(75, start["pitch"] + motion.pitch_delta))
        dx, dy = forward(start["yaw"] + motion.yaw_delta / 2)
        origin = np.asarray(start["position"], dtype=float)
        end = origin + [
            dx * motion.forward_m + dy * motion.strafe_m,
            dy * motion.forward_m - dx * motion.strafe_m,
            0.0,
        ]
        self.stream.frontier(end.tolist(), forward(yaw))
        target = visible_chunks(end, yaw, 22)
        target.add(chunk_at(end))
        deadline = time.monotonic() + 90
        while not target <= self.stream.committed.copy():
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Visible chunks still pending: {self.stream.status()}"
                )
            for key in sorted(target - self.stream.committed.copy()):
                self.stream.get(key)
            time.sleep(0.1)
        self.pose = dict(position=end.tolist(), yaw=yaw, pitch=pitch)
        if index == 0:
            doc, keys = self.opening, self.session["opening_chunks"]
        else:
            doc, keys = snapshot(self.stream, self.pose)
        runtime = WorldRuntime.from_config(WorldConfig.model_validate(doc))
        camera = runtime.initial_camera()
        frames, images, seen = [], [], {}
        for offset in range(17):
            u = offset / 16 if index == 0 else (offset + 1) / 17
            smooth = u * u * (3 - 2 * u)
            camera.position = origin + (end - origin) * u
            camera.yaw = start["yaw"] + motion.yaw_delta * smooth
            camera.pitch = start["pitch"] + (pitch - start["pitch"]) * smooth
            objects, view = render_visible(runtime, camera)
            for obj in objects:
                track = obj["track_id"]
                seen[track] = (
                    "ground"
                    if track.startswith("terrain:")
                    else obj["source_category"].partition(" (")[0]
                )
            frame = index * 17 + offset
            frames.append(
                dict(
                    frame_index=frame,
                    time_seconds=frame / 24,
                    objects=objects,
                    **frame_metadata(camera),
                )
            )
            images.append(view["image"].tobytes())
        added = set(map(tuple, keys)) - self.keys
        payload = dict(
            block=index,
            frames=frames,
            descriptions=seen,
            action=action,
            pose=self.pose,
            chunk_keys=keys,
            new_chunks=sorted(added),
            new_visible_tracks=sorted(seen.keys() - self.visible),
        )
        self.visible.update(seen)
        self.keys.update(added)
        write_json(self.root / "inputs" / f"{index:03}.json", payload)
        print(
            f"World block {index}: {len(keys)} ready chunks, {len(added)} newly used.",
            flush=True,
        )
        return images

    def close(self):
        self.stream.close()


def run_world(root):
    from jit_world import video_writer

    producer = WorldProducer(root)
    try:
        with video_writer(root / "world.mp4") as video:
            for index in range(producer.session["blocks"]):
                action = wait_json(root / "actions" / f"{index:03}.json")
                if action.get("finish"):
                    write_json(root / "inputs" / f"{index:03}.json", {"finish": True})
                    break
                for image in producer.block(index, action):
                    video.write(image)
    finally:
        producer.close()
