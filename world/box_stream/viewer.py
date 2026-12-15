import json
from pathlib import Path
import re
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import uvicorn

from .geometry import write_json
from .loop import Motion


class Control(Motion):
    command: Literal['start', 'move', 'finish']


def create_viewer(session, output):
    total = json.loads((session/'session.json').read_text())['blocks']
    actions = session/'actions'
    actions.mkdir(exist_ok=True)
    stream = output/'stream'
    lock = Lock()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def action_path(index):
        return actions/f'{index:03}.json'

    def state():
        path = stream/'manifest.json'
        manifest = json.loads(path.read_text()) if path.is_file() else None
        index = next((i for i in range(total) if not action_path(i).is_file()), total)
        published = len(manifest['segments']) if manifest else 0
        complete = bool(manifest and manifest['complete'])
        finishing = index > 0 and bool(json.loads(action_path(index - 1).read_text()).get('finish'))
        ready = index < total and published == index and not finishing and not complete
        return dict(next_block=index, total_blocks=total, ready=ready,
                    finishing=finishing, complete=complete, manifest=manifest)

    @app.get('/')
    def index():
        return FileResponse(Path(__file__).with_name('viewer.html'))

    @app.get('/opening.png')
    def opening_image():
        path = session/'first-frame.png'
        if not path.is_file():
            raise HTTPException(404, 'The opening image is pending')
        return FileResponse(path, media_type='image/png')

    @app.get('/api/state')
    def read_state():
        with lock:
            return state()

    @app.post('/api/control')
    def control(payload: Control):
        with lock:
            status = state()
            index = status['next_block']
            if not status['ready'] or (payload.command == 'start') != (index == 0):
                raise HTTPException(409, 'Wait for the current action to finish')
            if payload.command == 'finish':
                action = dict(finish=True)
            elif payload.command == 'move':
                action = payload.model_dump(exclude={'command'})
                if not any(action.values()):
                    raise HTTPException(422, 'Move or turn to generate the next block')
            else:
                action = Motion().model_dump()
            write_json(action_path(index), action)
            return dict(block=index, next_block=index + 1, finishing=payload.command == 'finish')

    @app.get('/stream/{name}')
    def video_fragment(name: str):
        if name != 'init.mp4' and not re.fullmatch(r'segment-\d{3}\.m4s', name):
            raise HTTPException(404, 'Unknown fragment')
        path = stream/name
        if not path.is_file():
            raise HTTPException(404, 'The fragment is pending')
        return FileResponse(path, media_type='video/mp4')

    return app


def view(session, output, port):
    uvicorn.run(create_viewer(session, output), host='127.0.0.1', port=port, access_log=False)
