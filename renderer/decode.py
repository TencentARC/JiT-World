import argparse
from pathlib import Path

import bootstrap  # noqa: F401  (adds the bundled sources to sys.path)
import torch
from stream_fragments import FragmentWriter


@torch.inference_mode()
def decode(model_root, output):
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig

    saved = torch.load(output/'latents.pt', map_location='cpu', weights_only=True)
    metadata = saved['metadata']
    device = torch.device('cuda')
    pipe = MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch.float32, device=str(device),
        model_configs=[ModelConfig(path=str(model_root/'Ref2VA/video_vae/source/model.safetensors'))],
        processor_config=None)
    vae = pipe.video_vae.eval().requires_grad_(False)
    pixels = vae.decode_video(saved['video'].to(device).float(), dtype=torch.float32).cpu()
    if pixels.shape != (1, 3, metadata['frames'], 480, 832) or not torch.isfinite(pixels).all():
        raise ValueError('Decoder returned invalid frames')
    writer = FragmentWriter(output/'stream', fps=metadata['fps'], total_frames=metadata['frames'])
    for block in pixels[0].split(17, dim=1):
        writer.append((block.clamp(0, 1)*255).round().byte().permute(1, 2, 3, 0).numpy())
    writer.finish(output/'generated.mp4')


def main():
    parser = argparse.ArgumentParser(description='Decode the generated video')
    parser.add_argument('--model-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    decode(args.model_root, args.output)


if __name__ == '__main__':
    main()
