"""Full-clip Stage 0.5 and causal per-block Stage 1 RGB/box encoders."""
from pathlib import Path
from contextlib import contextmanager, nullcontext
import torch
from diffsynth.pipelines.minimax_h3_audio_video import (
    MiniMaxH3Pipeline, ModelConfig, MiniMaxH3Unit_ReferenceEncoder, MiniMaxH3Unit_PromptEmbedder,
)
from rgb_codec import install_sampled_encoder


@contextmanager
def first_box_window(vae):
    original = vae.encode_temporal

    def encode(video):
        assert video.shape[2] == 22 and vae.clip_length == 17 and vae.token_drop == 3
        moments = vae.tiled_encode(video[:, :, :17])
        assert moments.shape[2] == 5
        return torch.cat((moments, moments[:, :, -2:]), dim=2)

    vae.encode_temporal = encode
    try:
        yield
    finally:
        vae.encode_temporal = original


def encode_box_latents(pipe, frames, *, first_window_only=False):
    if len(frames) != 17:
        raise ValueError('Each incoming box block must contain exactly 17 frames')


    padded = frames + [frames[-1]] * 5
    encoder = MiniMaxH3Unit_ReferenceEncoder()
    pipe.load_models_to_device(['video_vae'])
    with timed(pipe,'box_vae'), (first_box_window(pipe.video_vae) if first_window_only else nullcontext()):
        rows, _, h, w, prepared = encoder._encode_video_ref(pipe, padded, 22, 480, 480 * 832)
    frame_rows = (h // 2) * (w // 2)
    block = dict(kind='video', latent_t=5, latent_h=h, latent_w=w,
                 ref_audio_t=0, prepared_frames=prepared)
    return rows[:5 * frame_rows].detach().cpu(),block


def timed(pipe,name):
    measure=getattr(pipe,'encoding_timer',None)
    return measure(name) if measure is not None else nullcontext()


def encode_box_prompt(pipe, encoded, prompt, audio, audio_t):
    rows,block=encoded
    pipe.load_models_to_device(['text_encoder'])
    with timed(pipe,'qwen'):
        embeddings = MiniMaxH3Unit_PromptEmbedder().process(pipe, prompt, ref_blocks=[block])
    return dict(prompt=embeddings['prompt_embeds'].detach().cpu(),
                text_token_tags=embeddings['text_token_tags'].detach().cpu(),
                boxes=rows, box_h=block['latent_h'], box_w=block['latent_w'],
                height=30, width=52, audio=audio.cpu(), audio_t=audio_t)


def encode_boxes(pipe, frames, prompt, audio, audio_t, *, first_window_only=False):
    return encode_box_prompt(pipe,encode_box_latents(pipe,frames,first_window_only=first_window_only),prompt,audio,audio_t)


def load_encoders(model_root, device=None):
    root = Path(model_root) / 'Ref2VA'
    configs = []
    for folder, pattern in [('text_encoder', 'model*.safetensors'),
                            ('audio_vae', 'model.safetensors')]:
        paths = sorted((root / folder).glob(pattern))
        if not paths:
            raise FileNotFoundError(root / folder / pattern)
        configs.append(ModelConfig(path=[str(p) for p in paths]))

    device = torch.device(device) if device is not None else torch.device('cuda')
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    pipe = MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device,
        model_configs=configs, processor_config=ModelConfig(path=str(root / 'processor')))
    video_pipe = MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch.float32,device=device,
        model_configs=[ModelConfig(path=str(root/'video_vae/source/model.safetensors'))],processor_config=None)
    pipe.video_vae = install_sampled_encoder(video_pipe.video_vae)
    return pipe


@torch.no_grad()
def encode_labels(pipe, descriptions):
    """Batch independent native text prompts; cache identical labels on CPU."""
    from collections import OrderedDict
    from diffsynth.models.minimax_h3_text_encoder import presentation_t2va
    cache=getattr(pipe,'label_cache',None)
    if cache is None:cache=pipe.label_cache=OrderedDict()
    unique=list(dict.fromkeys(descriptions))
    result={text:cache[text] for text in unique if text in cache}
    missing=[text for text in unique if text not in result]
    for start in range(0,len(missing),16):
        texts=missing[start:start+16]
        rows=[presentation_t2va(pipe.tokenizer,text) for text in texts]
        lengths=[len(ids) for ids,_ in rows]
        ids=torch.zeros(len(rows),max(lengths),dtype=torch.long,device=pipe.device)
        mask=torch.zeros_like(ids)
        for i,(tokens,_) in enumerate(rows):
            ids[i,:len(tokens)]=tokens.to(pipe.device);mask[i,:len(tokens)]=1
        hidden=pipe.text_encoder.model(input_ids=ids,attention_mask=mask,
            output_hidden_states=False,use_cache=False,return_dict=True).last_hidden_state
        for i,text in enumerate(texts):
            result[text]=(hidden[i,:lengths[i]].to(pipe.torch_dtype).cpu().clone(),rows[i][1].cpu())
    for text in unique:
        cache[text]=result[text];cache.move_to_end(text)
    while len(cache)>512:cache.popitem(last=False)
    return [result[text] for text in descriptions]


