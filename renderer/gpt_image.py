from base64 import b64decode, b64encode
from io import BytesIO
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image


def generate_first_frame(guide, prompt):
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key:
        raise RuntimeError('Set OPENROUTER_API_KEY to generate the first frame with GPT Image')
    model = os.environ.get('OPENROUTER_IMAGE_MODEL', 'openai/gpt-image-2')
    endpoint = os.environ.get('OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1').rstrip('/')
    data_url = 'data:image/png;base64,' + b64encode(guide.read_bytes()).decode('ascii')
    payload = {
        'input_references': [{'type': 'image_url', 'image_url': {'url': data_url}}],
        'prompt': prompt,
        'model': model,
        'size': '1248x720',
        'quality': 'medium',
        'output_format': 'png',
        'n': 1,
        'provider': {'only': ['openai'], 'allow_fallbacks': False},
    }
    request = Request(endpoint+'/images', data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json', 'Authorization': 'Bearer '+key})
    try:
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
            request_id = response.headers.get('x-request-id')
    except HTTPError as error:
        raise RuntimeError(f'GPT Image returned HTTP {error.code}') from error
    try:
        image = b64decode(result['data'][0]['b64_json'], validate=True)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        raise ValueError('GPT Image returned no usable first frame') from error
    with Image.open(BytesIO(image)) as first_frame:
        if first_frame.size != (1248, 720):
            raise ValueError(f'GPT Image returned {first_frame.width}x{first_frame.height}, expected 1248x720')
    return image, {'source': 'gpt_image', 'model': model, 'request_id': request_id}
