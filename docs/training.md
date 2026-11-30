# Training notes

## Checkpoint lineage

The adapter is a rank-32 LoRA on the Wan2.2-TI2V-5B DiT. Target modules are `q,k,v,o,ffn.0,ffn.2`. Inference uses DiffSynth-Studio's `load_lora(pipe.dit, path, alpha=1)`. RL850 is the checkpoint used in the demo and revision collections.

The two-person SFT split contained 230 training clips and five validation clips. Its three-epoch schedule totaled 690 steps. Step 260 warm-started RL. The initial reward scored identity, action, and visibility. After RL500, training switched to the broader quality reward, then continued through RL550 to RL850. The final RL pool contained 140 two-person and 70 single-person conditions. Checkpoint numbers track effective optimizer updates.

| Quality reward component | Weight |
| --- | ---: |
| Identity | 0.25 |
| Action | 0.20 |
| Scene | 0.12 |
| Temporal stability | 0.15 |
| Color | 0.08 |
| Anatomy | 0.15 |
| Detail | 0.05 |

Severe anatomy defects and role swaps receive additional penalties. See the [recorded training configuration](../configs/rl850-training-record.json) for the exact settings and the [model card](https://huggingface.co/Hins763/wan2.2-ti2v-5b-rl850-lora) for checkpoint evaluation and data provenance.

## Entry points

`posttrain/wan_face_sft.py` reads a JSONL manifest of local video paths, train or validation splits, crops, and sampled face information. Prepare a compatible initialization LoRA and a holdout set before running face-weighted SFT.

`posttrain/wan_multi200.py train` calls `wan_rl2000_engine.py`. It reads the condition pool, successful SFT status, and SFT warm-start LoRA. Set the `sft_status`, condition paths, and reward dependencies in `posttrain/wan_i2v_posttrain.json` to the files in your training environment. Put `agent/` on `PYTHONPATH` and set `DEEPSEEK_API_KEY` to use Flash rewards.

```bash
python -c 'import sys; sys.path.insert(0, "posttrain"); from wan_rl2000_engine import tensor_smoke; tensor_smoke()'
python posttrain/wan_face_sft.py --help
python posttrain/wan_multi200.py --help
```

Exact training replay requires the original authorized examples, SFT initialization, condition pool, and optimizer state. The model repository distributes the inference LoRA and evaluation summaries.
