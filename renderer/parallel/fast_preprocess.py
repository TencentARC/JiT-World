import numpy as np
import torch


def install(pipe):
    original = pipe.preprocess_video

    def preprocess(video, torch_dtype=None, device=None, pattern='B C T H W', min_value=-1, max_value=1):
        assert pattern == 'B C T H W' and all(image.mode == 'RGB' for image in video)
        pixels = np.stack([np.asarray(image) for image in video])
        tensor = torch.from_numpy(pixels).to(device=device or pipe.device)
        tensor = tensor.to(dtype=torch_dtype or pipe.torch_dtype)
        tensor = tensor * ((max_value-min_value)/255) + min_value
        return tensor.permute(3,0,1,2).unsqueeze(0).contiguous()

    pipe.preprocess_video = preprocess

    def restore():
        pipe.preprocess_video = original

    return restore
