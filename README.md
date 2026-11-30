<h1 align="center">Wan Video Agent</h1>

<p align="center"><strong>Reference-driven video generation with frame-level review and automatic GIF revision.</strong></p>

<p align="center">
  <a href="#demo-gallery">Demo gallery</a> ·
  <a href="#agent-guided-revision">Before and after</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://huggingface.co/Hins763/wan2.2-ti2v-5b-rl850-lora">RL850 LoRA on Hugging Face ↗</a>
</p>

**Qwen-Image-2.1** stages the opening frame from reference images. **Wan2.2-TI2V-5B with the RL850 LoRA** animates the shot. A **DeepSeek Flash ReAct agent** inspects sampled frames, chooses a targeted revision, and selects the stronger reviewed result.

## Demo gallery

| Two-character interaction | Low-light portrait | Animal micro-motion |
| :---: | :---: | :---: |
| [![Two friends exchanging smiles outdoors in autumn](docs/media/autumn-friends.jpg)](docs/media/autumn-friends.gif) | [![A Black man typing on a laptop in dim light](docs/media/night-laptop.jpg)](docs/media/night-laptop.gif) | [![A red fox pricking its ears in a forest clearing](docs/media/woodland-fox.jpg)](docs/media/woodland-fox.gif) |
| **Autumn Friends** · One friend turns and they share a smile. | **Late-Night Typing** · Subtle hand motion in a fixed, low-light shot. | **Woodland Fox** · The ears perk up as the head turns slightly. |

Click a preview to open its GIF. All three clips were generated with RL850 and passed the agent's checks for appearance, action, visual quality, and loop continuity.

## Agent-guided revision

**Crochet Bear** · DeepSeek cited frames 0, 16, and 23 in the original, where the body shifted and the nod was unclear. It kept the first frame and seed, then rewrote the motion prompt to anchor the body and give the head a clear downward tilt and return. It selected the revised clip after a second review.

| Before · The body turns | After · The head nods and returns |
| :---: | :---: |
| [![Crochet bear before revision, with its body turned](docs/media/crochet-bear-before.jpg)](docs/media/crochet-bear-before.gif) | [![Crochet bear after revision, with its head tilted](docs/media/crochet-bear-revised.jpg)](docs/media/crochet-bear-revised.gif) |
| Action and loop checks failed. | All four checks passed on re-review. |

```mermaid
flowchart LR
    A[Reference images and motion brief] --> B[Qwen first frame]
    B --> C[Wan plus RL850 renders GIF]
    C --> D[DeepSeek frame-level review]
    D --> E[Select original or revision]
    D -- Revise motion or duration --> C
    D -- Regenerate first frame --> B
```

## Evaluation

Of 40 original GIFs, 33 were sent through one revision round. DeepSeek selected 23 revisions and retained 10 originals.

| Same-round review of 33 GIFs | Original passes | Selected version passes |
| --- | ---: | ---: |
| Action completion | 12/33 | **25/33** |
| Loop continuity | 5/33 | **8/33** |

Across the full set, **all-check passes rose from 7/40 to 12/40**. These are model-judged results for this collection. Loop seams, fine hand motion, and multi-subject occlusion remain common failure modes. The matched RL550 and RL850 comparison is in the [Hugging Face evaluation report](https://huggingface.co/Hins763/wan2.2-ti2v-5b-rl850-lora/blob/main/evaluation.json).

## Quick start

The tested environment used Linux, Python 3.10, PyTorch 2.6, CUDA 12.4, and one 48 GB RTX 4090. The local Wan and Qwen base model directories totaled approximately 64 GiB.

<details>
<summary>Environment and base-model installation</summary>

```bash
python3.10 -m venv .venv
source .venv/bin/activate
git clone https://github.com/modelscope/DiffSynth-Studio.git DiffSynth-Studio
git -C DiffSynth-Studio checkout 3f5fa5286fa6d35b3b12a739b4dde5500b191e5d
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements/wan.txt
python -m pip install --no-deps --target .deps/qwen21 -r requirements/qwen-overlay.txt
hf download Wan-AI/Wan2.2-TI2V-5B --local-dir models/Wan2.2-TI2V-5B
hf download Qwen/Qwen-Image-2.1 --local-dir models/Qwen-Image-2.1
```

The Qwen dependencies load from a separate directory. Edit the [inference configuration](configs/inference.json) to point to your own model and dependency paths.

</details>

Download the adapter and verify its checksum. During private review, use a Hugging Face account with access to the model repository.

```bash
hf download Hins763/wan2.2-ti2v-5b-rl850-lora \
  wan2.2-ti2v-5b-rl850.safetensors SHA256SUMS.txt --local-dir adapters
(cd adapters && sha256sum -c SHA256SUMS.txt)
```

Set `DEEPSEEK_API_KEY` in your environment and provide a reference image. The review step sends the relevant reference images or sampled frames to DeepSeek.

```bash
python scripts/run_gif.py --preset batch \
  --reference ./input/character.png --people 1 \
  --opening "A seated fox faces the camera, with all paws visible." \
  --intent "The fox raises its right front paw once and returns to its resting pose." \
  --initial-profile short --seed 42 --output runs/fox-gif
```

To start from an existing keyframe, use `--first-frame ./input/opening.png` in place of `--reference` and `--opening`. For multiple subjects, list the references in left-to-right order. Each run writes frame evidence, revision choices, and the final selection to `trace.json`.

| Preset | Resolution | Qwen steps | Wan steps |
| --- | ---: | ---: | ---: |
| `batch` | 640 × 384 | 22 | 18 |
| `standard` | 832 × 480 | 28 | 24 |

Wan renders at 24 fps. The short and extended profiles use 49 and 81 source frames. GIFs export at 12 fps and run for approximately 2 and 3.33 seconds. Use `--resume-draft` to review an existing GIF or `--compare-checkpoint` for fixed-input checkpoint comparisons.

## Repository guide

- [Agent and review](agent/) includes single- and multi-subject GIFs, two-character MP4, and frame-level revision.
- [Wan inference](inference/) includes direct image-to-video inference, LoRA loading, and MP4 export.
- [Post-training](posttrain/) includes face-weighted SFT, SDE-Flow-GRPO, and the quality reward.
- [Operations guide](docs/operations.md) and [training notes](docs/training.md) cover batch review, training settings, and checkpoint lineage.

<details>
<summary>Demo credits and upstream terms</summary>

| Demo | Reference |
| --- | --- |
| Autumn Friends | Julio Lopez · [Pexels](https://www.pexels.com/photo/two-friends-smiling-outdoors-in-autumn-29711471/) |
| Late-Night Typing | Theo Decker · [Pexels](https://www.pexels.com/photo/man-typing-on-his-laptop-5955108/) |
| Woodland Fox | Rok Romih · [Pexels](https://www.pexels.com/photo/curious-red-fox-in-wild-nature-4382003/) |
| Crochet Bear | Nikita Nikitin · [Pexels](https://www.pexels.com/photo/close-up-of-handmade-toys-11007818/) |

The GIFs are generated examples conditioned on those references. Applicable upstream terms are available in the [Pexels License](https://www.pexels.com/license/), the [Wan2.2 model card](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), and the [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE).

</details>
