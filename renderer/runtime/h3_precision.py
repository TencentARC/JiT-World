"""Preserve H3's six FP32 modules and BF16 Transformer in the local wrapper."""
from types import MethodType
import torch
from safetensors import safe_open


# SolarWM's proj_in/audio_proj_in/time_embedder.linear_{1,2}/proj_out/
# audio_proj_out, using the names in the original DiffSynth H3 checkpoint.
FP32_MODULE_NAMES = (
    'video_patch_proj',
    'audio_patch_proj',
    'time_embedder.proj_in',
    'time_embedder.proj_out',
    'final_layer.video_out',
    'final_layer.audio_out',
)
FP32_PARAMETER_NAMES = frozenset(
    f'{owner}.{slot}' for owner in FP32_MODULE_NAMES for slot in ('weight', 'bias')
)


@torch.no_grad()
def restore_fp32_parameters(dit, checkpoint_paths):
    """Reload the 12 FP32 tensors after the general loader casts the model BF16.

    Casting rounded BF16 parameters back to FP32 cannot recover the original
    values. Read only the named tensors from the source shards and require that
    those source tensors really are FP32. Call before attaching LoRA/optimizer.
    """
    parameters = dict(dit.named_parameters())
    missing = FP32_PARAMETER_NAMES - parameters.keys()
    if missing:
        raise ValueError(f'H3 model is missing FP32 parameters: {sorted(missing)}')
    restored = {}
    for path in checkpoint_paths:
        with safe_open(str(path), framework='pt', device='cpu') as source:
            for name in FP32_PARAMETER_NAMES.intersection(source.keys()):
                value = source.get_tensor(name)
                if value.dtype != torch.float32:
                    raise ValueError(f'Source H3 parameter {name} is {value.dtype}, expected FP32')
                if value.shape != parameters[name].shape:
                    raise ValueError(f'Source H3 shape differs for {name}')
                restored[name] = value
    missing = FP32_PARAMETER_NAMES - restored.keys()
    if missing:
        raise ValueError(f'H3 checkpoint is missing FP32 parameters: {sorted(missing)}')
    for name, value in restored.items():
        parameter = parameters[name]
        parameter.data = value.to(device=parameter.device)
    return {name: str(parameters[name].dtype) for name in sorted(restored)}


def _linear_input_dtype(module, args):
    return (args[0].to(module.weight.dtype), *args[1:])


def _time_embedding_dtype(module, args, kwargs):
    # The native MLP casts its sinusoidal features using this argument before
    # proj_in. Override it here, before any BF16 rounding can happen.
    return args, {**kwargs, 'dtype': module.proj_in.weight.dtype}


def _embed_mixed_precision(self, *, x, audio_x, text_embeddings_selected,
                          unique_timesteps, img_pos, audio_pos, text_pos,
                          refiner_cu_seqlens, refiner_max_seqlen, seq_len, device):
    """Native H3 packing, preserving FP32 inputs until their FP32 projection."""
    dtype = self.condition_proj.weight.dtype
    x_rows = x.view(-1, x.shape[-1]).index_select(0, img_pos)
    video_embed = self.video_patch_proj(x_rows.to(self.video_patch_proj.weight.dtype))
    audio_rows = audio_x.view(-1, audio_x.shape[-1]).index_select(0, audio_pos)
    audio_embed = self.audio_patch_proj(audio_rows.to(self.audio_patch_proj.weight.dtype))
    text_embed = self.condition_proj(text_embeddings_selected.to(device=device, dtype=dtype))
    text_embed = self.token_refiner(text_embed, cu_seqlens=refiner_cu_seqlens,
                                   max_seqlen=refiner_max_seqlen)
    embeddings = torch.zeros((seq_len, self.hidden_size), device=device, dtype=dtype)
    embeddings.index_add_(0, text_pos, text_embed.to(dtype)[:text_pos.shape[0]])
    embeddings.index_add_(0, img_pos, video_embed.to(dtype)[:img_pos.shape[0]])
    embeddings.index_add_(0, audio_pos, audio_embed.to(dtype)[:audio_pos.shape[0]])
    t_emb = self.time_embedder(unique_timesteps, dtype=self.time_embedder.proj_in.weight.dtype)
    return embeddings, t_emb


def install_precision_casts(dit):
    """Bridge FP32 IO/time and BF16 blocks without editing shared DiffSynth."""
    dit._embed = MethodType(_embed_mixed_precision, dit)
    dit.time_embedder.register_forward_pre_hook(_time_embedding_dtype, with_kwargs=True)
    for block in dit.blocks:
        block.adaln_proj.linear.register_forward_pre_hook(_linear_input_dtype)
    dit.final_layer.adaln_proj.linear.register_forward_pre_hook(_linear_input_dtype)
    dit.final_layer.video_out.register_forward_pre_hook(_linear_input_dtype)
    dit.final_layer.audio_out.register_forward_pre_hook(_linear_input_dtype)
    return dit
