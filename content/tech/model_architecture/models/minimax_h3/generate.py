"""MiniMax-H3 FL2VA: t2va, then fl2va from the diffusers astronaut.

One ModularPipeline denoises video and stereo audio together. Needs the
diffusers conversion of the FL2VA checkpoint. ComponentsManager offloads
onto one GPU. Each mp4 muxes both streams.

t2va is the release canvas: 768x1344, 124 frames at 24 fps (~5.17s).
fl2va takes that same length and uses the astronaut as the first frame.
The canvas follows the image.


python -m pip install diffusers==0.43.0 transformers==5.24.1 av==19.0.2

src code ref: https://github.com/huggingface/diffusers/tree/v0.43.0/src/diffusers/modular_pipelines/minimax_h3

  python generate.py
"""

import argparse
from pathlib import Path

import torch

from diffusers import ComponentsManager, ModularPipeline
from diffusers.utils import load_image
from diffusers.utils.export_utils import encode_video


DEFAULT_MODEL_PATH = "/lustre/fsw/portfolios/coreai/users/yunshengn/hf_ckpts/MiniMaxAI/MiniMax-H3-diffusers"

# The diffusers docs astronaut, used as the fl2va first frame.
FIRST_FRAME_IMAGE = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg"
PROMPT = "The astronaut turns toward the camera and takes one slow step, dust lifting around the boots."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--first_frame_image", default=FIRST_FRAME_IMAGE)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    # Release 16:9 canvas: short edge 768, area-capped, then rounded to 32.
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    # 5s at 24 fps is 120 frames; the video VAE requires 17n+5, so 124.
    parser.add_argument("--num_frames", type=int, default=124)
    # Sigma-grid points, terminal 0 included: 50 points, 49 forwards.
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run(pipe, prompt, output, height, width, num_frames, steps, seed, first_frame_image=None) -> None:
    call_kwargs = {
        "prompt": prompt,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "generator": torch.Generator().manual_seed(seed),
        "output": ["videos", "audio", "sampling_rate"],
    }
    call_kwargs["height"] = height
    call_kwargs["width"] = width
    if first_frame_image is not None:
        call_kwargs["image"] = first_frame_image

    canvas = f"{height}x{width}"
    print(f"generating {output.name}  {canvas}  frames={num_frames}  steps={steps} ...", flush=True)
    result = pipe(**call_kwargs)

    videos = result["videos"]
    audio = result["audio"]
    sampling_rate = result["sampling_rate"]
    if audio is None or sampling_rate is None:
        raise RuntimeError("pipeline returned no audio or sampling_rate.")
    # Decode is (1, 2, samples); encode_video wants (channels, samples).
    waveform = audio[0] if audio.ndim == 3 else audio
    output.parent.mkdir(parents=True, exist_ok=True)
    encode_video(
        videos[0],
        fps=24,
        output_path=str(output),
        audio=waveform,
        audio_sample_rate=sampling_rate,
    )
    print(f"wrote {output}")


def main() -> None:
    args = parse_args()

    print(f"loading blocks from {args.model_path} ...", flush=True)
    manager = ComponentsManager()
    pipe = ModularPipeline.from_pretrained(args.model_path, components_manager=manager)
    pipe.load_components(dtype=torch.bfloat16)
    manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="12GB")
    print(f"loaded: {type(pipe).__name__}", flush=True)

    run(
        pipe,
        args.prompt,
        args.output / "t2va.mp4",
        args.height,
        args.width,
        args.num_frames,
        args.steps,
        args.seed,
    )
    run(
        pipe,
        args.prompt,
        args.output / "fl2va.mp4",
        args.height,
        args.width,
        args.num_frames,
        args.steps,
        args.seed,
        first_frame_image=load_image(args.first_frame_image),
    )


if __name__ == "__main__":
    main()
