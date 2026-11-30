# Operations guide

## Generate an MP4 from a keyframe

This command renders with RL850 and records generation settings and CUDA memory in a JSON sidecar.

```bash
python inference/infer_24fps.py \
  --model-dir models/Wan2.2-TI2V-5B \
  --lora adapters/wan2.2-ti2v-5b-rl850.safetensors \
  --image ./input/opening.png --prompt "The subject waves once and lowers its hand." \
  --width 640 --height 384 --frames 49 --steps 18 --seed 42 --output runs/wan-smoke/clip.mp4
```

## Direct a two-character video

The agent makes upright, front-facing references before assigning roles and staging the scene. Its person localization and tracking tools use a torchvision SSDLite checkpoint.

```bash
python -c 'import torch; from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights as W; torch.save(W.DEFAULT.get_state_dict(progress=True, check_hash=True), "agent/detector.pth")'
export WAN_MODEL_DIR="$PWD/models/Wan2.2-TI2V-5B"
export WAN_LORA="$PWD/adapters/wan2.2-ti2v-5b-rl850.safetensors"
python agent/direct_two_character_video.py \
  --left ./input/a.png --right ./input/b.png \
  --model models/Qwen-Image-2.1 --image-deps .deps/qwen21 \
  --wan-script inference/infer_24fps.py --diffsynth DiffSynth-Studio \
  --intent "A on the left waves once. B on the right nods in response." \
  --output runs/two-character --resolution 832x480 --seed 42
```

## Run a single-GPU collection

Place one JSON brief per case in the output directory's `queue/` folder. Each brief has a unique `id`, a list of absolute `references` paths, `opening`, `motion`, `people`, `profile`, and `seed`. Use `short` or `extended` for `profile`. Describe an action with a visible endpoint so it can be evaluated from frames.

```bash
python agent/run_gif_collection.py \
  --base "$PWD" --agent "$PWD/agent" \
  --checkpoint "$PWD/adapters/wan2.2-ti2v-5b-rl850.safetensors" \
  --output "$PWD/runs/my-collection" --total 1 --workers 2
```

Set `--total` to the number of briefs. Workers can wait for several API reviews in parallel. Linux `flock` serializes rendering on the GPU. The controller writes decisions to `cases/*/result.json` and selected GIFs to `finished/`.

## Review an existing GIF or compare checkpoints

For an existing GIF, add a `baseline` object to the brief or pass the equivalent JSON to `--resume-draft`. The object contains `gif`, `first_frame`, `gif_sha256`, `first_frame_sha256`, `frames`, `motion_prompt`, `profile`, `seed`, and `checkpoint`. Batch mode also uses `wan_steps`. Use absolute paths for `gif`, `first_frame`, and `checkpoint`. The director verifies the source, preserves the Wan seed, and can render one revision for a matched review.

Use `--compare-checkpoint` to lock the first frame, seed, motion prompt, resolution, and duration across two checkpoint renders. The gallery scripts in `agent/` assemble the project's 40-GIF collection and 33-case review from existing media, thumbnails, and manifests.
