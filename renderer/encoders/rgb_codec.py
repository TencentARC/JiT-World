"""SolarWM RGB posterior sampling, FP16 round, then BF16 normalized cache."""
from types import MethodType
import torch
from diffsynth.models.minimax_h3_video_vae import _VIDEO_LATENTS_MEAN, _VIDEO_LATENTS_STD


def posterior_sample(moments, seed=42):
    mean, logvar = moments.chunk(2, dim=1)
    std = (.5*logvar.clamp(-30.,20.)).exp()
    noise = torch.randn(mean.shape, generator=torch.Generator().manual_seed(seed),
                        dtype=mean.dtype, device='cpu').to(mean.device)
    return mean + std*noise


@torch.no_grad()
def encode_sampled_video(self, video, dtype=None, process_image=False, tiled=True,
                         tile_size=256, tile_overlap=64, seed=42):
    # Official Diffusers H3 keeps the VAE modules FP32 even with a BF16
    # pipeline. The caller must load these weights directly in FP32.
    x = self.processor.transform_tensor(video.float())
    self.tile_size,self.tile_overlap_min = tile_size,tile_overlap
    if x.ndim == 4:
        x = x.unsqueeze(2)
    moments = self.tiled_encode(x) if process_image else self.encode_temporal(x)
    z = posterior_sample(moments,seed)
    if process_image:
        z = z[:,:,:1]
    z = z.half().float().cpu()
    mean = torch.tensor(_VIDEO_LATENTS_MEAN).view(1,-1,1,1,1)
    std = torch.tensor(_VIDEO_LATENTS_STD).view(1,-1,1,1,1)
    return ((z-mean)/std).to(device=video.device,dtype=torch.bfloat16)


def install_sampled_encoder(vae):
    if any(p.dtype != torch.float32 for p in vae.parameters()):
        raise ValueError('Load the original RGB VAE in FP32 before posterior sampling')
    vae.encode_video = MethodType(encode_sampled_video,vae)
    return vae
