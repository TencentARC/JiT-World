import json
import math
import sqlite3
from threading import Event, Lock, Thread
import time

from app.schema.world import WorldConfig

from .assets import coarse_world
from .exploration import region_key
from .geometry import write_json
from .opening import landmarks


CHUNK_METERS = 16
STARTUP_RADIUS_METERS = 30


def chunk_at(position):
    return tuple(math.floor(value / CHUNK_METERS) for value in position[:2])


def nearby_chunks(position, radius=STARTUP_RADIUS_METERS):
    x, y = position[:2]
    x0, y0 = chunk_at((x - radius, y - radius))
    x1, y1 = chunk_at((x + radius, y + radius))
    result = set()
    for cx in range(x0, x1 + 1):
        for cy in range(y0, y1 + 1):
            dx = max(cx * CHUNK_METERS - x, x - (cx + 1) * CHUNK_METERS, 0)
            dy = max(cy * CHUNK_METERS - y, y - (cy + 1) * CHUNK_METERS, 0)
            if math.hypot(dx, dy) < radius:
                result.add((cx, cy))
    return result


def chunk_request(world, key, neighbors=()):
    x, y = key
    size = CHUNK_METERS
    return {
        **world,
        "chunk": {"x": x, "y": y},
        "bounds_xy": [x * size, y * size, (x + 1) * size, (y + 1) * size],
        "neighbor_context": list(neighbors),
    }


class ChunkStream:
    def __init__(self, explorer, world, *, opening_view=()):
        self.explorer = explorer
        self.world = world
        root = explorer.output / world["world_id"]
        root.mkdir(parents=True, exist_ok=True)
        identity = root / "world.json"
        if identity.is_file() and json.loads(identity.read_text()) != world:
            raise ValueError("Use a new world ID for a different prompt or seed")
        write_json(identity, world)
        opening = root / "opening.json"
        self.spawn = None
        self.position = None
        self.starting_chunks = set(opening_view)
        if opening.is_file():
            plan = json.loads(opening.read_text())
            self.spawn = plan["waypoints_xy_m"][0]
            self.starting_chunks.update(nearby_chunks(self.spawn))
            self.starting_chunks.update(
                key for key, _, item in landmarks(plan) if item["ahead_m"] <= 30
            )
        self.lock = Lock()
        self.db = sqlite3.connect(root / "chunks.sqlite3", check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS chunks (x INTEGER, y INTEGER, body TEXT, PRIMARY KEY (x, y));
            CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, time REAL, kind TEXT, body TEXT);
            CREATE TABLE IF NOT EXISTS requests (x INTEGER, y INTEGER, source TEXT, expiry REAL,
                priority INTEGER, PRIMARY KEY (x, y, source));
        """)
        self.committed = set(self.db.execute("SELECT x,y FROM chunks"))
        self.wanted = []
        self.errors = {}
        self.ready_regions = {}
        self.region_started = None
        self.stop = Event()
        self.threads = [
            Thread(target=work, daemon=True) for work in (self._plan, self._build)
        ]
        for thread in self.threads:
            thread.start()

    def frontier(self, position, forward):
        with self.lock, self.db:
            if self.spawn is None:
                self.spawn = position[:2]
                self.starting_chunks.update(nearby_chunks(self.spawn))
            if self.starting_chunks - self.committed:
                self.position = [*self.spawn, *position[2:]]
                self.wanted = sorted(self.starting_chunks)
                spawn_chunk = chunk_at(self.spawn)
                for key in self.wanted:
                    priority = abs(key[0] - spawn_chunk[0]) + abs(
                        key[1] - spawn_chunk[1]
                    )
                    self._request(key, "startup", priority)
            else:
                self.position = list(position)
                self._update_frontier(position, forward)
        return self.status()

    def _update_frontier(self, position, forward):
        cx, cy = chunk_at(position)
        px, py = position[:2]
        fx, fy = forward
        dx, dy = (
            (1 if fx >= 0 else -1, 0)
            if abs(fx) >= abs(fy)
            else (0, 1 if fy >= 0 else -1)
        )
        nearby = {(cx + x, cy + y) for x in range(-3, 4) for y in range(-3, 4)}
        ahead = {
            (cx + dx * step - dy * side, cy + dy * step + dx * side)
            for step in range(1, 25)
            for side in range(-2, 3)
        }

        def order(key):
            x, y = key
            distance = max(0, 16 * x - px, px - 16 * (x + 1)) + max(
                0, 16 * y - py, py - 16 * (y + 1)
            )
            steps = abs(x - cx) + abs(y - cy)
            return (
                steps if key in nearby else 9,
                distance,
                -((x - cx) * dx + (y - cy) * dy),
                key,
            )

        wanted = sorted(nearby | ahead, key=order)
        positions = self.db.execute(
            "SELECT x,y FROM requests WHERE source='prefetch'"
        ).fetchall()
        self.db.executemany(
            "DELETE FROM requests WHERE x=? AND y=? AND source='prefetch'",
            [key for key in positions if key not in nearby and key not in ahead],
        )
        for key in wanted:
            self._request(key, "prefetch", order(key)[0])
        self.wanted = wanted

    def _request(self, key, source, priority):
        if key in self.committed:
            return
        expiry = 0 if source == "startup" else time.time() + 30
        previous = self.db.execute(
            "SELECT expiry,priority FROM requests WHERE x=? AND y=? AND source=?",
            (*key, source),
        ).fetchone()
        if previous and previous[1] == priority and previous[0] > expiry - 5:
            return
        self.db.execute(
            "INSERT OR REPLACE INTO requests VALUES (?,?,?,?,?)",
            (*key, source, expiry, priority),
        )

    def requests(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT x,y FROM requests WHERE expiry=0 OR expiry>? ORDER BY priority,rowid",
                (time.time(),),
            ).fetchall()
            if self.starting_chunks - self.committed:
                rows = [key for key in rows if key in self.starting_chunks]
            return [key for key in dict.fromkeys(rows) if key not in self.committed]

    def _region_ready(self, region):
        path = (
            self.explorer.output
            / self.world["world_id"]
            / "regions"
            / f"{region[0]}_{region[1]}.json"
        )
        try:
            stamp = path.stat().st_mtime_ns
        except FileNotFoundError:
            return False
        cached = self.ready_regions.get(region)
        if cached is None or cached[0] != stamp:
            plan = json.loads(path.read_text())
            versions = {
                "landscape_version": 1,
                "scatter_placement_version": 1,
                "interior_design_version": 7,
                "asset_box_style_version": 1,
            }
            cached = (
                stamp,
                all(plan.get(key) == value for key, value in versions.items()),
            )
            self.ready_regions[region] = cached
        return cached[1]

    def _available(self, kind, key):
        with self.lock:
            return (
                self.errors.get((kind, key), {}).get("retry_at", 0) <= time.monotonic()
            )

    def _failed(self, kind, key, exc):
        with self.lock:
            count = self.errors.get((kind, key), {}).get("attempts", 0) + 1
            self.errors[kind, key] = dict(
                kind=kind,
                key=list(key),
                attempts=count,
                error=str(exc)[:500],
                retry_at=time.monotonic() + min(120, 10 * 2 ** min(count - 1, 4)),
            )

    def _plan(self):
        while not self.stop.is_set():
            for key in self.requests():
                region = region_key(*key)
                if not self._region_ready(region) and self._available("region", region):
                    break
            else:
                self.stop.wait(0.25)
                continue
            with self.lock:
                self.region_started = (region, time.monotonic())
            try:
                self.explorer.region(chunk_request(self.world, key))
                with self.lock:
                    self.errors.pop(("region", region), None)
            except Exception as exc:
                self._failed("region", region, exc)
            finally:
                with self.lock:
                    self.region_started = None

    def _build(self):
        while not self.stop.is_set():
            key = next(
                (
                    key
                    for key in self.requests()
                    if self._region_ready(region_key(*key))
                    and self._available("chunk", key)
                ),
                None,
            )
            if key is None:
                self.stop.wait(0.1)
                continue
            x, y = key
            with self.lock:
                neighbors = [
                    obj
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if (obj := self._read((x + dx, y + dy))) is not None
                ]
            context = [
                {
                    "chunk": item["request"],
                    "world_facts": {"live_content": item["live_content"]},
                }
                for item in neighbors
            ]
            try:
                chunk = self.explorer.generate(chunk_request(self.world, key, context))
                world = coarse_world(WorldConfig.model_validate(chunk["world"]))
                chunk["world"] = WorldConfig.model_validate(
                    world.model_dump()
                ).model_dump(mode="json")
                event = dict(
                    chunk=list(key),
                    spaces=len(world.spaces),
                    objects=len(world.objects),
                    model_inference=chunk["model_inference"],
                )
                with self.lock, self.db:
                    if self.stop.is_set():
                        return
                    self.db.execute(
                        "INSERT INTO chunks VALUES (?,?,?)", (*key, json.dumps(chunk))
                    )
                    self.db.execute(
                        "INSERT INTO events(time, kind, body) VALUES (?,?,?)",
                        (time.time(), "chunk_integrated", json.dumps(event)),
                    )
                    self.db.execute("DELETE FROM requests WHERE x=? AND y=?", key)
                    self.committed.add(key)
                    self.errors.pop(("chunk", key), None)
            except Exception as exc:
                self._failed("chunk", key, exc)
            self.stop.wait(0.02)

    def _read(self, key):
        row = self.db.execute(
            "SELECT body FROM chunks WHERE x=? AND y=?", key
        ).fetchone()
        return json.loads(row[0]) if row else None

    def get(self, key):
        with self.lock, self.db:
            chunk = self._read(key)
            if chunk is not None:
                return {**chunk, "reused_world_chunk": True}
            if key in self.starting_chunks or self.starting_chunks <= self.committed:
                self._request(key, "player", -2)
        return {"request": dict(zip(("x", "y"), key)), "status": "pending"}

    def events(self, after=0, limit=500):
        with self.lock:
            return [
                dict(id=i, time=t, kind=k, data=json.loads(body))
                for i, t, k, body in self.db.execute(
                    "SELECT id,time,kind,body FROM events WHERE id>? ORDER BY id LIMIT ?",
                    (after, limit),
                )
            ]

    def status(self):
        with self.lock:
            active = self.region_started
            return dict(
                ready_chunks=sum(key in self.committed for key in self.wanted),
                position=self.position,
                starting_chunks=sorted(self.starting_chunks),
                starting_ready_chunks=len(self.starting_chunks & self.committed),
                startup_ready=bool(self.starting_chunks)
                and self.starting_chunks <= self.committed,
                target_chunks=len(self.wanted),
                active_region=None
                if active is None
                else dict(region=list(active[0]), seconds=time.monotonic() - active[1]),
                errors=list(self.errors.values())[-3:],
            )

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join()
        self.db.close()
