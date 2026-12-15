from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Path as RoutePath
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, FiniteFloat
import uvicorn

from .exploration import LiveExplorer
from .geometry import write_json
from .opening import Opening, plan_opening
from .planner import Planner
from .session import ChunkStream


WORLD_ID_PATTERN = r"^[a-zA-Z0-9_-]{1,80}$"


class WorldRequest(BaseModel):
    world_id: str = Field(pattern=WORLD_ID_PATTERN)
    world_prompt: str = Field(min_length=1, max_length=2000)
    generation_seed: int = 42


class OpeningRequest(WorldRequest):
    distance_m: float = Field(default=168, gt=0, le=384)
    opening: Opening | None = None


class Chunk(BaseModel):
    x: int
    y: int


class ChunkRequest(WorldRequest):
    chunk: Chunk


class Frontier(BaseModel):
    request: ChunkRequest
    forward: tuple[FiniteFloat, FiniteFloat]
    position: tuple[FiniteFloat, FiniteFloat, FiniteFloat]


class ViewRequest(Frontier):
    pitch: FiniteFloat = Field(default=-3, ge=-80, le=80)


class GeometryRequest(Frontier):
    revision: str | None = None


class Batch(BaseModel):
    requests: list[ChunkRequest] = Field(min_length=1, max_length=8)


def create_app(explorer):
    sessions = {}
    lock = Lock()

    @asynccontextmanager
    async def lifespan(_app):
        yield
        for session in sessions.values():
            session.close()

    app = FastAPI(title="JiT-World Box Streaming", lifespan=lifespan)

    def register(world):
        with lock:
            session = sessions.get(world["world_id"])
            if session is None:
                try:
                    session = ChunkStream(explorer, world)
                except ValueError as exc:
                    raise HTTPException(409, str(exc)) from exc
                sessions[world["world_id"]] = session
            if session.world != world:
                raise HTTPException(
                    409, "Use a new world ID for a different prompt or seed"
                )
            return session

    @app.get("/", include_in_schema=False)
    def exploration_page():
        return FileResponse(Path(__file__).with_name("explore.html"))

    @app.get("/status")
    def status():
        return dict(
            ready=True, world_geometry="box", world_planner=explorer.planner.model_name
        )

    @app.post("/live/opening")
    def opening(payload: OpeningRequest):
        world = payload.model_dump(
            include={"world_id", "world_prompt", "generation_seed"}
        )
        path = explorer.output / world["world_id"] / "opening.json"
        if path.is_file():
            raise HTTPException(409, "This world already has an opening plan")
        scene = dict(
            id=world["world_id"],
            world_prompt=world["world_prompt"],
            route={"distance_m": payload.distance_m},
        )
        plan = (
            payload.opening.model_dump(mode="json")
            if payload.opening
            else plan_opening(explorer.planner, scene, world["generation_seed"])
        )
        with lock:
            if world["world_id"] in sessions or path.is_file():
                raise HTTPException(
                    409, "Choose the opening before the first frontier update"
                )
            write_json(path, plan)
        return dict(
            opening=plan, starting_chunks=register(world).status()["starting_chunks"]
        )

    @app.get("/live/opening/{world_id}")
    def saved_opening(world_id: str = RoutePath(pattern=WORLD_ID_PATTERN)):
        root = explorer.output / world_id
        try:
            return dict(
                world=json.loads((root / "world.json").read_text()),
                opening=json.loads((root / "opening.json").read_text()),
            )
        except FileNotFoundError as exc:
            raise HTTPException(404, "Unknown world") from exc

    @app.post("/live/frontier")
    def frontier(payload: Frontier):
        if payload.forward == (0, 0):
            raise HTTPException(422, "The viewing direction must be nonzero")
        request = payload.request
        world = request.model_dump(exclude={"chunk"})
        return register(world).frontier(payload.position, payload.forward)

    @app.post("/live/view")
    def view(payload: ViewRequest):
        from .explore_view import render_view

        if payload.forward == (0, 0):
            raise HTTPException(422, "The viewing direction must be nonzero")
        stream = register(payload.request.model_dump(exclude={"chunk"}))
        status = stream.frontier(payload.position, payload.forward)
        if not status["startup_ready"]:
            return status
        image = render_view(stream, status["position"], payload.forward, payload.pitch)
        return Response(image, media_type="image/jpeg")

    @app.post("/live/geometry")
    def geometry(payload: GeometryRequest):
        from .explore_view import geometry_view

        if payload.forward == (0, 0):
            raise HTTPException(422, "The viewing direction must be nonzero")
        stream = register(payload.request.model_dump(exclude={"chunk"}))
        status = stream.frontier(payload.position, payload.forward)
        if status["startup_ready"]:
            status.update(geometry_view(stream, status["position"], payload.revision))
        return status

    @app.post("/live/generate")
    def generate(payload: Batch):
        results = []
        for request in payload.requests:
            session = register(request.model_dump(exclude={"chunk"}))
            results.append(session.get((request.chunk.x, request.chunk.y)))
        return {"results": results}

    @app.get("/live/progress")
    def progress():
        with lock:
            return {
                "worlds": {key: session.status() for key, session in sessions.items()}
            }

    @app.get("/agent/worlds/{world_id}/events")
    def events(world_id: str, after: int = 0):
        if world_id not in sessions:
            raise HTTPException(404, "Unknown world")
        return {"events": sessions[world_id].events(after)}

    return app


def serve(output, port):
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY before starting the service")
    output.mkdir(parents=True, exist_ok=True)
    planner = Planner(
        key,
        output / "api",
        os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
    )
    app = create_app(LiveExplorer(planner, output / "worlds"))
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)
