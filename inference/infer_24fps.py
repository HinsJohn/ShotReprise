"""Run local Wan2.2-TI2V-5B inference with an optional DiffSynth LoRA."""

import argparse
import json
import os
from pathlib import Path
import time


REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO / "models" / "Wan2.2-TI2V-5B"
NEGATIVE_PROMPT = "blurry, low quality, deformed, static"


def model_files(directory):
    parts = sorted(directory.glob("diffusion_pytorch_model-*.safetensors"))
    text_encoder = directory / "models_t5_umt5-xxl-enc-bf16.pth"
    vae = directory / "Wan2.2_VAE.pth"
    tokenizer = directory / "google" / "umt5-xxl"
    if len(parts) != 3 or not all(p.is_file() and p.stat().st_size for p in (*parts, text_encoder, vae)):
        raise ValueError(f"Incomplete official Wan2.2-TI2V-5B weights in {directory}")
    if not tokenizer.is_dir() or not any(tokenizer.iterdir()):
        raise ValueError(f"Missing tokenizer in {tokenizer}")
    return parts, text_encoder, vae, tokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=os.environ.get("WAN_MODEL_DIR", str(DEFAULT_MODEL)))
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image")
    parser.add_argument("--lora", default=os.environ.get("WAN_LORA"))
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.frames < 5 or args.frames % 4 != 1 or args.steps < 1 or min(args.width, args.height) < 32:
        parser.error("use 4n+1 frames, positive denoising steps, and dimensions of at least 32 pixels")
    if any(path and not Path(path).is_file() for path in (args.image, args.lora)):
        parser.error("--image and --lora must be existing files")
    parts, text_encoder, vae, tokenizer = model_files(Path(args.model_dir).expanduser().resolve())

    import torch
    from PIL import Image
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    from diffsynth.utils.data import save_video

    if not torch.cuda.is_available():
        raise RuntimeError("Wan inference requires a CUDA device in this configuration.")
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(path=[str(p) for p in parts]), ModelConfig(path=str(text_encoder)),
                       ModelConfig(path=str(vae))],
        tokenizer_config=ModelConfig(path=str(tokenizer)), redirect_common_files=False,
    )
    if args.lora:
        pipe.load_lora(pipe.dit, args.lora, alpha=1)
    conditioning = {}
    if args.image:
        with Image.open(args.image) as source:
            conditioning["input_image"] = source.convert("RGB")
    video = pipe(prompt=args.prompt, negative_prompt=NEGATIVE_PROMPT,
                 height=args.height, width=args.width, num_frames=args.frames,
                 num_inference_steps=args.steps, seed=args.seed, tiled=True, **conditioning)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_video(video, str(target), fps=24, quality=7)
    report = {"args": vars(args), "wall_seconds": time.monotonic() - start,
              "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
              "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
              "gpu": torch.cuda.get_device_name()}
    target.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
