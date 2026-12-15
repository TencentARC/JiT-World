"""Bind actual first-frame visual acceptance to the exact conditioning inputs."""
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

CHECKS = ('categories', 'counts', 'placement', 'scale', 'occlusion', 'camera', 'no_extra_objects', 'environment_complete')


def attach_first_frame(recording, source, *, provenance=None):
    recording = Path(recording)
    request = json.loads((recording/'request.json').read_text())
    folder = recording/'reference'
    reference = folder/'reference.png'
    if (folder/'REFERENCE_REVIEW.json').exists():
        raise ValueError('Use the bundled first frame or make a separate recording')
    if (recording/request['reference_image']).resolve() != reference.resolve():
        raise ValueError('Use the bundled first frame for this recording')
    guide_digest = hashlib.sha256((recording/'guide.png').read_bytes()).hexdigest()
    with Image.open(source) as image:
        first_frame = ImageOps.exif_transpose(image).convert('RGB').resize((832, 480), Image.Resampling.LANCZOS)
    folder.mkdir(exist_ok=True)
    temporary = reference.with_suffix('.tmp.png')
    first_frame.save(temporary)
    temporary.replace(reference)
    metadata = {'source': 'provided_image'} if provenance is None else dict(provenance)
    metadata.update(status='complete', guide_sha256=guide_digest,
        reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
    complete = folder/'REFERENCE_COMPLETE.json'
    temporary = complete.with_suffix('.tmp')
    temporary.write_text(json.dumps(metadata, indent=2)+'\n')
    temporary.replace(complete)


def require_reference_review(recording):
    recording = Path(recording)
    path = recording/'reference/REFERENCE_REVIEW.json'
    if not path.is_file():
        raise ValueError('First-frame visual review required before DMD conditioning')
    review = json.loads(path.read_text())
    if review.get('status') not in ('passed', 'approved_for_trial') or not review.get('observations'):
        raise ValueError('First frame has not passed visual review')
    if review['status'] == 'passed' and any(review.get('checks', {}).get(key) is not True for key in CHECKS):
        raise ValueError('First-frame geometry/identity checks have not all passed')
    for name in ('guide.png', 'reference_layout.json', 'reference/reference.png'):
        digest = hashlib.sha256((recording/name).read_bytes()).hexdigest()
        if review.get('sha256', {}).get(name) != digest:
            raise ValueError('First-frame review does not match current inputs: '+name)
    request = json.loads((recording/'request.json').read_text())
    reference = (recording/request['reference_image']).resolve()
    if not reference.is_relative_to(recording.resolve()) or hashlib.sha256(reference.read_bytes()).hexdigest() != review['sha256']['reference/reference.png']:
        raise ValueError('The reference in request.json differs from the reviewed image')
    return review


def require_generated_reference(recording, reference):
    folder = Path(recording)/'reference'
    value = json.loads((folder/'REFERENCE_COMPLETE.json').read_text())
    if (value.get('status') != 'complete' or reference.resolve() != (folder/'reference.png').resolve()
            or hashlib.sha256(reference.read_bytes()).hexdigest() != value.get('reference_sha256')
            or hashlib.sha256((Path(recording)/'guide.png').read_bytes()).hexdigest() != value.get('guide_sha256')):
        raise ValueError('Generated reference does not match this recording')
    return value
