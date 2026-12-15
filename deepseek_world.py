import json
import math
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Box(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    id: str = Field(pattern=r'^[a-z][a-z0-9_]{0,39}$')
    label: str = Field(min_length=1, max_length=60)
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    color: tuple[int, int, int]

    @field_validator('size')
    @classmethod
    def positive_size(cls, value):
        if any(not 0.04 <= number <= 28 for number in value):
            raise ValueError('Box sizes must be in [0.04, 28] metres')
        return value

    @field_validator('color')
    @classmethod
    def rgb_color(cls, value):
        if any(not 0 <= channel <= 255 for channel in value):
            raise ValueError('RGB channels must be in [0, 255]')
        return value


class CameraKey(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    fraction: float = Field(ge=0, le=1)
    position: tuple[float, float, float]
    yaw: float = Field(ge=-360, le=360)
    pitch: float = Field(ge=-45, le=45)


class Layout(BaseModel):
    boxes: list[Box] = Field(min_length=3, max_length=24)
    camera: list[CameraKey] = Field(min_length=2, max_length=8)


INSTRUCTIONS = '''Return exactly one JSON object. Plan a simple outdoor 3D scene from the supplied description in a 28 m by 28 m plot, with X and Y in [0,28] and flat Z=0. WorldOS will create the floor and sky. Use 5 to 14 axis-aligned boxes for named physical objects, for example a cabin, a bench, a planter, a tree trunk, and its separate crown. Dimensions are full sizes in metres, and box centers must put objects on the ground or a visible support. Use plain descriptive physical labels and realistic RGB values. Reserve a clear route. The camera must translate, start around 1.65 m above the ground, and look toward at least two scene objects in its first frame. A yaw of 0 looks along positive Y and 90 looks along positive X. Pitch 0 is level; slightly negative looks downward. The keyframe fractions start at 0, end at 1, and increase strictly. Each path segment must be clear of every box. Aim for walking speed for the supplied clip duration. Use this JSON shape: {"boxes":[{"id":"stone_bench","label":"stone bench","center":[12,11,0.36],"size":[1.8,0.5,0.72],"color":[159,150,133]}],"camera":[{"fraction":0,"position":[14,5,1.65],"yaw":0,"pitch":-2},{"fraction":1,"position":[14,10,1.65],"yaw":12,"pitch":-2}]}'''


def ask_deepseek(description, duration, *, correction=None):
    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        raise RuntimeError('Set DEEPSEEK_API_KEY to plan a scene with DeepSeek')
    endpoint = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/')
    model = os.environ.get('DEEPSEEK_MODEL', 'deepseek-flash')
    prompt = f'Clip duration: {duration:.2f} seconds. Scene description: {description}'
    if correction:
        prompt += '\nCorrect the preceding layout error in the new plan: '+correction
    payload = dict(model=model, max_tokens=3000, thinking={'type': 'disabled'},
        response_format={'type': 'json_object'}, messages=[{'role': 'system', 'content': INSTRUCTIONS},
        {'role': 'user', 'content': prompt}])
    request = Request(endpoint+'/chat/completions', data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer '+key})
    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f'DeepSeek returned HTTP {error.code}') from error
    choice = result['choices'][0]
    content = choice['message'].get('content') or ''
    if choice.get('finish_reason') != 'stop' or not content.strip():
        raise ValueError('DeepSeek did not return a complete layout')
    return Layout.model_validate_json(content)


def make_scenario(description, blocks, layout):
    from app.schema.world import WorldConfig
    from app.runtime.world_runtime import WorldRuntime
    from app.renderer.visible_boxes import render_visible

    keys = layout.camera
    if keys[0].fraction != 0 or keys[-1].fraction != 1 or any(a.fraction >= b.fraction for a, b in zip(keys, keys[1:])):
        raise ValueError('Camera fractions must increase from 0 to 1')
    if sum(math.dist(a.position, b.position) for a, b in zip(keys, keys[1:])) < 0.3:
        raise ValueError('The camera must move at least 0.3 metres')
    if any(not (0.3 <= x <= 27.7 and 0.3 <= y <= 27.7 and 1.2 <= z <= 2.1) for x, y, z in (k.position for k in keys)):
        raise ValueError('Camera path must stay on the plot at walking eye height')

    objects = []
    for box in layout.boxes:
        x, y, z = box.center
        width, length, height = box.size
        if not (0 <= x-width/2 < x+width/2 <= 28 and 0 <= y-length/2 < y+length/2 <= 28 and z-height/2 >= -0.05):
            raise ValueError(f'{box.id} extends outside the plot or below the floor')
        objects.append(dict(id=box.id, category=box.label, center=box.center, extent_local=box.size,
            appearance={'color': box.color}))
    first = keys[0]
    world = WorldConfig.model_validate(dict(id='deepseek_scene',
        coordinate_system=dict(handedness='right', up_axis='z', unit='meter'),
        spaces=[dict(id='ground', kind='outdoor', floor_polygon=[[0, 0], [28, 0], [28, 28], [0, 28]],
            floor_z=0, floor_color=[116, 117, 91], ceiling_z=18)], sky_color=[139, 172, 200], objects=objects,
        camera_start=dict(position=first.position, orientation=dict(yaw=first.yaw, pitch=first.pitch),
            horizontal_fov_deg=73, display_resolution=[832, 480], render_resolution=[832, 480], near=0.05, far=45)))

    camera_path = []
    segment = 0
    for index in range(blocks*17):
        time = index/(blocks*17-1)
        while time > keys[segment+1].fraction:
            segment += 1
        a, b = keys[segment:segment+2]
        fraction = (time-a.fraction)/(b.fraction-a.fraction)
        position = [start+fraction*(end-start) for start, end in zip(a.position, b.position)]
        yaw = a.yaw + fraction*((b.yaw-a.yaw+180)%360-180)
        pitch = a.pitch + fraction*(b.pitch-a.pitch)
        for box in layout.boxes:
            if all(abs(p-c) < half/2+0.16 for p, c, half in zip(position, box.center, box.size)):
                raise ValueError(f'The camera path intersects {box.id}')
        camera_path.append(dict(position=position, yaw=yaw, pitch=pitch, roll=0.0))

    runtime = WorldRuntime.from_config(world)
    visible, _ = render_visible(runtime, runtime.initial_camera())
    if len({obj['track_id'] for obj in visible} & {box.id for box in layout.boxes}) < 2:
        raise ValueError('The first camera pose must show at least two scene objects')
    return dict(prompt=description, blocks=blocks, world=world.model_dump(mode='json'), camera_path=camera_path)


def plan(description, blocks):
    if not description.strip() or type(blocks) is not int or not 1 <= blocks <= 120:
        raise ValueError('Supply a scene description and 1 to 120 blocks')
    try:
        return make_scenario(description, blocks, ask_deepseek(description, blocks*17/24))
    except ValueError as error:
        return make_scenario(description, blocks, ask_deepseek(description, blocks*17/24, correction=str(error)))
