"""Few-step sampling with the Generated History DMD student, using native H3 data-ward time.

H3 keeps its existing spatial/temporal masks, box conditions and full memories.
DMDConfig mirrors the configuration stored in the checkpoint, so it keeps every saved field.
"""
from dataclasses import asdict, dataclass
import math

import torch

from solarwm.backends.minimax_h3.distributed import broadcast_sp_tensor
from solarwm.backends.minimax_h3.torch_flow import (
    make_shifted_schedule, predict_clean_sample, scale_noise,
)


@dataclass(frozen=True)
class DMDConfig:
    denoising_steps: int = 4
    shift: float = 3.
    critic_updates_per_student: int = 5
    student_lr: float = 2e-6
    critic_lr: float = 4e-7
    noise_probability: float = .5
    noise_max: float = .5
    saturation_probability: float = .9
    saturation_min: float = .3
    saturation_max: float = 1.7
    score_sigma_min: float = .02
    score_sigma_max: float = .98

    def __post_init__(self):
        if self.denoising_steps < 1 or self.critic_updates_per_student < 1:
            raise ValueError('Denoising steps and critic ratio must be positive')
        if any(not math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('DMD settings must be finite')
        if min(self.shift, self.student_lr, self.critic_lr) <= 0:
            raise ValueError('Shift and learning rates must be positive')
        if any(not 0 <= p <= 1 for p in (self.noise_probability, self.saturation_probability, self.noise_max)):
            raise ValueError('History noise/probabilities must be in [0,1]')
        if not 0 < self.saturation_min < 1 < self.saturation_max:
            raise ValueError('Saturation range must straddle one')
        if not 0 < self.score_sigma_min < self.score_sigma_max < 1:
            raise ValueError('Score noise must exclude both endpoints')


def random_tensor(shape, rng, device, *, normal=False):
    fn = torch.randn if normal else torch.rand
    value = fn(shape, device=device, dtype=torch.float32, generator=rng)
    return broadcast_sp_tensor(value)


def noise_like(x, rng):
    return random_tensor(x.shape, rng, x.device, normal=True)


def velocity(model, item, z, t, *, endpoint=False):
    with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.device.type == 'cuda'):
        return model(z, t, item['conditions'], item['clean_history'],
                     item['clean_history_conditions'], item['first_frame'], None,
                     r=torch.ones_like(t) if endpoint else t,
                     scene_history=item['scene_history']).float()


@dataclass
class Trace:
    clean: torch.Tensor
    noisy: torch.Tensor
    timestep: torch.Tensor
    exit_index: int


@torch.no_grad()
def rollout(model, item, rng, cfg, *, exit_index):
    """Generate one block, returning the clean prediction at denoising step `exit_index`."""
    target = item['target']  # Shape only; no current GT content enters the model.
    device = next(model.parameters()).device
    if not 0 <= exit_index < cfg.denoising_steps:
        raise ValueError('Denoising exit is outside the sampling schedule')
    times = make_shifted_schedule(cfg.denoising_steps+1, shift=cfg.shift, device=device).timesteps
    z = random_tensor(target.shape, rng, device, normal=True)
    selected = None
    for index, t in enumerate(times):
        x0 = predict_clean_sample(z, velocity(model, item, z, t, endpoint=True), t)
        if index == exit_index:
            selected = Trace(x0.detach().clone(), z.detach().clone(), t.detach().clone(), index)
            break
        if index+1 < len(times):
            z = scale_noise(x0, noise_like(x0, rng), times[index+1])
    return selected


