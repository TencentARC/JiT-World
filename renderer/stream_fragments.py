"""Publish complete, timestamped fMP4 segments before exposing their manifest."""
import json
from pathlib import Path
import struct
import subprocess
import time
import shutil


def ffmpeg_executable():
    # The GPU environment installs the wheel; local UI checks use system FFmpeg.
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ModuleNotFoundError:
        executable = shutil.which('ffmpeg')
        if executable is None:
            raise RuntimeError('Install imageio-ffmpeg or provide FFmpeg for video segments')
        return executable


def atomic_bytes(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def boxes(data, start=0, end=None):
    end = len(data) if end is None else end
    while start < end:
        assert end - start >= 8, 'Truncated MP4 header'
        size, kind = struct.unpack_from('>I4s', data, start)
        header = 8
        if size == 1:
            size = struct.unpack_from('>Q', data, start + 8)[0]
            header = 16
        if size == 0:
            size = end - start
        assert header <= size <= end - start, 'Invalid MP4 box length'
        yield kind, start, start + header, start + size
        start += size


def timestamp_fragment(data, start_frame, index, fps):
    """The encoder emits one independent 17-frame fragment with a fixed timescale."""
    timescale = 24000
    init = bytearray()
    media = bytearray()
    for kind, start, payload, end in boxes(data):
        if kind in (b'ftyp', b'moov'):
            init.extend(data[start:end])
        elif kind in (b'moof', b'mdat'):
            piece = bytearray(data[start:end])
            if kind == b'moof':
                timestamped = False
                for child, _, child_payload, child_end in boxes(piece, payload-start, len(piece)):
                    if child == b'mfhd':
                        struct.pack_into('>I', piece, child_payload+4, index+1)
                    if child == b'traf':
                        for entry, _, entry_payload, _ in boxes(piece, child_payload, child_end):
                            if entry == b'tfdt':
                                version = piece[entry_payload]
                                value = start_frame * timescale // fps
                                struct.pack_into('>Q' if version == 1 else '>I', piece, entry_payload+4, value)
                                timestamped = True
                assert timestamped, 'The fragment has no decode timestamp'
            media.extend(piece)
    assert init and media
    return bytes(init), bytes(media)


class FragmentWriter:
    def __init__(self, root, fps=24, total_frames=119, lookahead=1):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        assert not (self.root/'manifest.json').exists(), 'Do not overwrite a published stream'
        self.fps, self.total_frames = fps, total_frames
        assert fps > 0 and total_frames >= 17 and total_frames % 17 == 0
        self.total_blocks = total_frames//17
        self.lookahead = lookahead
        self.frames, self.segments, self.initialization = 0, [], None
        self.began = time.monotonic()

    def append(self, frames):
        assert frames.dtype.name == 'uint8' and tuple(frames.shape) == (17, 480, 832, 3)
        assert self.frames + len(frames) <= self.total_frames
        command = [ffmpeg_executable(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                   '-s', '832x480', '-r', str(self.fps), '-i', 'pipe:0', '-an',
                   '-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency',
                   '-crf', '18', '-profile:v', 'high', '-level:v', '3.1', '-pix_fmt', 'yuv420p',
                   '-bf', '0', '-g', '17', '-keyint_min', '17', '-sc_threshold', '0',
                   '-video_track_timescale', '24000', '-movflags',
                   'empty_moov+default_base_moof+frag_keyframe+skip_trailer', '-f', 'mp4', 'pipe:1']
        result = subprocess.run(command, input=frames.tobytes(), capture_output=True, check=True, timeout=120)
        index = len(self.segments)
        init, media = timestamp_fragment(result.stdout, self.frames, index, self.fps)
        if self.initialization is None:
            self.initialization = init
            atomic_bytes(self.root/'init.mp4', init)
        else:
            assert self.initialization == init, 'The codec initialization changed between segments'
        name = 'segment-%03d.m4s' % index
        atomic_bytes(self.root/name, media)
        self.segments.append(dict(index=index, url=name, start_frame=self.frames,
                                  frame_count=len(frames), bytes=len(media),
                                  ready_seconds=time.monotonic()-self.began))
        self.frames += len(frames)
        self.publish(False)

    def publish(self, complete):
        atomic_json(self.root/'manifest.json', dict(schema='jit-world-stream-v1',
            mime_type='video/mp4; codecs="avc1.64001f"', init_segment='init.mp4',
            segments=list(self.segments), total_frames=self.total_frames, fps=self.fps,
            total_blocks=self.total_blocks, complete=complete, stable_frames=self.frames,
            decoder_lookahead_blocks=min(self.lookahead, self.total_blocks-1)))

    def finish(self, target, *, early=False):
        if early and self.segments:
            self.total_frames, self.total_blocks = self.frames, len(self.segments)
        assert self.frames == self.total_frames and len(self.segments) == self.total_blocks
        joined = self.root/'complete.fmp4.tmp'
        with joined.open('wb') as stream:
            stream.write(self.initialization)
            for item in self.segments:
                stream.write((self.root/item['url']).read_bytes())
        target = Path(target)
        temporary = target.with_name(target.stem+'.tmp.mp4')
        subprocess.run([ffmpeg_executable(), '-v', 'error', '-y', '-i', str(joined), '-c', 'copy',
                        '-movflags', '+faststart', str(temporary)], check=True, capture_output=True, timeout=120)
        temporary.replace(target)
        joined.unlink()
        self.publish(True)
