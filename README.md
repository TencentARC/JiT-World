# JiT-World: Just-in-Time Worlds

[![arXiv](https://img.shields.io/badge/arXiv-Paper-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.22951) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface&logoColor=000000)](https://huggingface.co/TencentARC/JiT-World) [![Daily Paper](https://img.shields.io/badge/Hugging%20Face-Daily%20Paper-FFD21E?logo=huggingface&logoColor=000000)](https://huggingface.co/papers/2612.22951) [![Project Page](https://img.shields.io/badge/Project%20Page-Website-2563EB)](https://volcverse.github.io/JiT-World) [![YouTube Trailer](https://img.shields.io/badge/YouTube-Trailer-FF0000?logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=qsIKHf3FgEI) [![X](https://img.shields.io/badge/X-Post-000000?logo=x&logoColor=white)](https://x.com/volcverse/status/2132780571202068798)


![JiT-World builds and renders new regions as the user explores](assets/teaser.png)

**An agentic world model that grows where you go.** JiT-World builds new regions on demand as the user explores. The world engine preserves the effects of interactions and keeps updating the world outside the current view.

JiT-World connects a coding agent and a streaming video model through boxes. The agent specifies object positions, sizes, and trajectories in 3D. The world engine projects them into 2D boxes, and the video model generates each block from those boxes, the first frame, text, and past clips retrieved by camera pose. This division lets the agent plan layouts and actions while the video model supplies detailed geometry, appearance, and motion. Box layouts take fewer tokens and less time to generate than coarse meshes, and 2D box tracks provide training pairs from ordinary videos.

This release uses DeepSeek for world construction and a Generated History DMD model based on MiniMax-H3 for video rendering.

This release covers five uses:

1. **Plan and record a world with DeepSeek**.
2. **Render a recording** with our checkpoint.
3. **Run the full pipeline** with one command to plan the world, generate the first frame, and render the video.
4. **Expand a 3D box world during exploration** with the DeepSeek streaming backend.
5. **Generate video while steering a live world** with the closed-loop backend and a distributed video model for rapid block generation.

## Installation

From the repository root, create a Conda environment and install the dependencies:

```bash
conda create -n jit-world -c conda-forge python=3.12 pip "ffmpeg=*=gpl_*" -y
conda activate jit-world
python -m pip install -r requirements.txt
```

The GPL build of FFmpeg includes `libx264`. JiT-World uses `ffmpeg` and `ffprobe` to record and verify preview videos.

`requirements.txt` installs the environment for world construction, first-frame preparation and video rendering, including distributed rendering. The Linux wheels use PyTorch 2.10.0 with CUDA 12.8.

### Download and configure the weights

Video rendering requires the `Ref2VA` weights from [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/main/Ref2VA) and the [JiT-World LoRA checkpoint](https://huggingface.co/TencentARC/JiT-World/blob/main/lora.pt). From the repository root, run:

```bash
hf download MiniMaxAI/MiniMax-H3 --include "Ref2VA/*" --local-dir checkpoints/MiniMax-H3
hf download TencentARC/JiT-World lora.pt --local-dir checkpoints/JiT-World
```

Set the paths in [`config.json`](config.json) to match the download locations:

```json
{
  "renderer": {
    "model_root": "checkpoints/MiniMax-H3",
    "dmd_checkpoint": "checkpoints/JiT-World/lora.pt",
    "processes": 1
  }
}
```

If you already have the weights, set `model_root` to the **parent directory** of `Ref2VA` and `dmd_checkpoint` to the `lora.pt` file. Relative paths start from the directory where you run the command. Use `processes: 1` for one GPU or `processes: 4` for four GPUs.

To test the setup without a DeepSeek API key, go straight to [Render a recording](#2-render-a-recording-with-the-dmd-checkpoint). The example includes a recording and its first frame.

## 1. Plan a world with DeepSeek

```bash
export DEEPSEEK_API_KEY=...
python jit_world.py deepseek \
  --description examples/deepseek/sunny_park.txt \
  --output runs/sunny-park \
  --record-only
```

This command writes the 3D layout, projected boxes and preview videos to `runs/sunny-park/recording/`. It also saves `runs/sunny-park/recording/guide.png` and `runs/sunny-park/recording/reference_prompt.txt` for first-frame generation.

## 2. Render a recording with the DMD checkpoint

Each example folder below is ready to render. `annotation.json` stores the projected 2D boxes and camera pose for each frame. The matching first frame is at `reference/reference.png`. To generate a first frame with GPT Image, use `guide.png` and `reference_prompt.txt` from the same folder as the image and text inputs.

```bash
python jit_world.py render \
  --recording examples/recordings/park-lavender-path \
  --output runs/park-lavender-path \
  --config config.json
```

The command writes the video to `runs/park-lavender-path/video/generated.mp4`. Use a new output directory for each run. To render your own recording with an image you supply, pass `--first-frame` followed by the image path.

| Example | Scene |
| --- | --- |
| [`park-lavender-path`](examples/recordings/park-lavender-path/) | Walk along a gravel path through an autumn park and glance toward a lavender planter |
| [`garden-bench-right`](examples/recordings/garden-bench-right/) | Look away and return to see the man standing to the right of the stone bench |
| [`carriage-push-zoom`](examples/recordings/carriage-push-zoom/) | Hitchcock zoom on a suitcase in a railway carriage |

### Box previews

**Park walk** · [3D box video](examples/recordings/park-lavender-path/world.mp4) · [2D box video](examples/recordings/park-lavender-path/boxes.mp4)

![Park walk with the 3D box world and projected 2D boxes side by side](examples/recordings/park-lavender-path/box-preview.gif)

**Garden bench revisit** · [3D box video](examples/recordings/garden-bench-right/world.mp4) · [2D box video](examples/recordings/garden-bench-right/boxes.mp4)

![Garden bench revisit with the 3D box world and projected 2D boxes side by side](examples/recordings/garden-bench-right/box-preview.gif)

**Carriage Hitchcock zoom** · [3D box video](examples/recordings/carriage-push-zoom/world.mp4) · [2D box video](examples/recordings/carriage-push-zoom/boxes.mp4)

![Carriage Hitchcock zoom with the 3D box world and projected 2D boxes side by side](examples/recordings/carriage-push-zoom/box-preview.gif)

## 3. Plan and render in one command

Fill in the empty environment variables with your own keys before running this example.

```bash
export DEEPSEEK_API_KEY=""
export OPENROUTER_API_KEY=""
python jit_world.py deepseek \
  --description examples/deepseek/sunny_park.txt \
  --output runs/sunny-park-video \
  --config config.json
```

After DeepSeek plans the scene, JiT-World generates the first frame with GPT Image and renders the video from that frame and the projected boxes. Our first-frame implementation follows [Code Video Model's reference-image example](https://github.com/code-video-model/CodeVideoModel/blob/main/cvm/reference.py).

The video is then rendered to `runs/sunny-park-video/render/video/generated.mp4`. Add `--prepare-only` to stop after the first frame. To render that prepared recording later:

```bash
python jit_world.py render \
  --recording runs/sunny-park-video/recording \
  --output runs/sunny-park-video/render \
  --config config.json
```

| Environment variable | Default |
| --- | --- |
| `DEEPSEEK_MODEL` | `deepseek-flash` |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` |
| `OPENROUTER_IMAGE_MODEL` | `openai/gpt-image-2` (an override must support reference images and custom image sizes) |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` |

## 4. Explore a streaming 3D box world

This mode draws the 3D box world in the browser. Set `DEEPSEEK_API_KEY` and start the world service from the repository root:

```bash
python jit_world.py deepseek-live --output runs/grassland-live --port 8767
```

Open [the exploration page](http://127.0.0.1:8767), enter a scene description, and click **Start exploration**. Once the starting area is ready, **use the mouse to look around and WASD to move**. Click the view to capture the mouse and press **Esc** to release it. You can also drag the view to look around.

The view distance is 55 m. DeepSeek builds nearby and upcoming areas in the background as you explore. Press **Ctrl+C** in the terminal to stop the service.

## 5. Steer a live world and generate video

Use the mouse to look around and hold **WASD** to move through the world. The viewer keeps generating video as you steer, including input received while a block is rendering. Once it plays through that input, it waits at the current view until you move again.

Use a new session directory and set `DEEPSEEK_API_KEY` for the world process.

```bash
python jit_world.py closed-loop prepare --description examples/deepseek/sunny_park.txt --session runs/live --blocks 120
```

Preparation waits for the starting area to finish, then writes `runs/live/guide.png` and `runs/live/reference_prompt.txt`. Use this guide and prompt with GPT Image and save the matching 832 × 480 image as `runs/live/first-frame.png`.

Set `renderer.processes` to `4` in `config.json`. The closed-loop renderer uses four GPUs and generated a 17-frame video block in about 1.3 seconds in our benchmark. Start the following commands in three separate terminals, each in the repository root with the environment activated.

**Terminal 1 — world backend.** Set `DEEPSEEK_API_KEY` in this terminal.

```bash
python jit_world.py closed-loop world --session runs/live
```

**Terminal 2 — video renderer.**

```bash
python jit_world.py closed-loop render --session runs/live --config config.json --output runs/live-video
```

**Terminal 3 — video viewer.**

```bash
python jit_world.py closed-loop view --session runs/live --output runs/live-video
```

Open [the live video viewer](http://127.0.0.1:8768) and click **Start**. Click the video to capture the mouse, or drag the video to look around. Press **Esc** to release the mouse. Click **Finish and save** when you are done. The renderer saves to `runs/live-video/generated.mp4`. The session also saves and ends when it reaches the `--blocks` limit.

## Limitations

Limited compute constrained the scale of our video model training. Most training clips come from Sekai and depict scene exploration. We believe that scaling up training with larger, more diverse datasets can further improve visual detail and interaction quality. 

Nevertheless, our results show that JiT-World can support on-demand construction and persistent interactions within an open-ended world. We hope JiT-World provides a good baseline and useful insights for future work on worlds built on demand and helps advance AI-native gaming.

## License

JiT-World’s code is licensed under the [Apache License 2.0](LICENSE). Third-party components retain their respective licenses. Model weights are distributed separately under their own terms.

## Citation

```bibtex
@article{zhao2026jitworld,
  title   = {Just-in-Time Worlds: An Agentic World Model That Grows Where You Go},
  author  = {Zhao, Canyu and Xiang, Xunzhi and Yu, Zhu and Hu, Wenbo and Liu, Kunhao and Chen, Hao and Liu, Mingyu and Wang, Weijie and Geng, Hua and Shi, Duochao and Li, Liyang and Shan, Ying and Shen, Chunhua},
  journal = {arXiv preprint arXiv:2612.22951},
  year    = {2026}
}
```

## Acknowledgments

We used Codex to organize the code for this release.
