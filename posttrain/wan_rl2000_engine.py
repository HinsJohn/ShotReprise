import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoImageProcessor, AutoModel


def transition(latent, velocity, sigma, next_sigma, upper, noise_level):
    variance_rate = noise_level ** 2 * sigma / (1 - (upper if sigma == 1 else sigma))
    dt = next_sigma - sigma
    tail = latent[:, :, 1:]
    velocity = velocity[:, :, 1:].float()
    mean = tail + dt * (velocity + variance_rate / (2 * sigma) *
                        (tail + (1 - sigma) * velocity))
    return mean, math.sqrt(-dt * variance_rate)


def log_prob(tail, mean, std):
    return (-0.5 * ((tail - mean) / std).square()).mean() - math.log(std * math.sqrt(2 * math.pi))


class CropReward:
    def __init__(self, directory):
        if not (directory / "ready").exists():
            raise RuntimeError("Verified DINOv2 weights required")
        self.processor = AutoImageProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True).eval()

    @torch.no_grad()
    def __call__(self, image, frames, box):
        images = [image.crop(box), *(frame.crop(box) for frame in frames)]
        batch = self.processor(images=images, return_tensors="pt")
        normalized = torch.nn.functional.normalize(self.model(**batch).last_hidden_state[:, 0], dim=-1)
        similarity = (normalized[1:] @ normalized[0]).clamp(-1, 1)
        pixels = torch.from_numpy(np.stack([np.asarray(crop.resize((96, 96))) for crop in images[1:]]))
        motion = float((pixels[1:].float() - pixels[:-1].float()).abs().mean() / 255)
        appearance = float(0.7 * similarity.mean() + 0.3 * similarity.min())
        reward = (0.5 + 0.5 * appearance) * min(1.0, motion / 0.045)
        return {"reward": reward, "appearance": appearance, "crop_motion": motion}


def tensor_smoke():
    initial = torch.randn(1, 4, 4, 5, 5)
    velocity = torch.randn_like(initial, requires_grad=True)
    mean, std = transition(initial, velocity, 1.0, 0.92, 0.92, 0.7)
    observed = mean.detach() + std * torch.randn_like(mean)
    value = log_prob(observed, mean, std)
    value.backward()
    assert torch.isfinite(value) and not velocity.grad[:, :, :1].any()
    assert velocity.grad[:, :, 1:].abs().sum() > 0


def run(root, output, conditions, groups, settings):
    sys.path.insert(0, str(root / "DiffSynth-Studio" / "examples" / "wanvideo" / "model_training"))
    from train import WanTrainingModule
    from diffsynth.pipelines.wan_video import WanVideoUnit_PromptEmbedder
    from diffsynth.utils.data import save_video

    config = json.loads((root / "posttrain" / "wan_i2v_posttrain.json").read_text())
    status = json.loads((root / config["sft_status"]).read_text())
    if status["exit_code"] != 0:
        raise RuntimeError("SFT did not finish successfully")
    checkpoint = Path(settings["sft_checkpoint"])
    model = root / config["base_model"]
    paths = [sorted(str(path) for path in model.glob("diffusion_pytorch_model-*.safetensors")),
             str(model / "models_t5_umt5-xxl-enc-bf16.pth"), str(model / "Wan2.2_VAE.pth")]
    assert len(paths[0]) == 3
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    trainer = WanTrainingModule(
        model_paths=json.dumps(paths), tokenizer_path=str(model / "google/umt5-xxl"),
        lora_base_model="dit", lora_target_modules="q,k,v,o,ffn.0,ffn.2",
        lora_rank=settings["lora_rank"], lora_checkpoint=str(checkpoint), device="cuda")
    pipe = trainer.pipe
    trainer.eval()
    pipe.scheduler.set_timesteps(settings["denoise_steps"], training=False)
    sigmas = pipe.scheduler.sigmas.tolist() + [0.0]
    assert sigmas[0] <= 1 and all(a > b for a, b in zip(sigmas, sigmas[1:]))
    assert pipe.dit.fuse_vae_embedding_in_latents
    trainable = {key: value for key, value in pipe.dit.named_parameters() if value.requires_grad}
    assert trainable and all("lora_" in name for name in trainable)
    for parameter in trainable.values():
        parameter.data = parameter.data.float()
    optimizer = torch.optim.AdamW(trainable.values(), lr=settings["learning_rate"], weight_decay=0)
    reference = {key: parameter.detach().cpu().clone() for key, parameter in trainable.items()}
    reward_model = CropReward(root / config["reward"]["appearance_model"])
    frames = settings["frames"]
    height, width = settings["height"], settings["width"]
    count = settings["samples_per_group"]
    stream = settings.get("condition_stream")
    eval_only = settings.get("eval_only", False)
    assert stream and groups >= 1 and count >= 2 and frames > 1
    replay_steps = set(np.linspace(1, len(sigmas) - 3, 3, dtype=int).tolist())
    shape = (1, pipe.vae.model.z_dim, (frames - 1) // 4 + 1,
             height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor)
    update_count = 0
    output.mkdir(parents=True, exist_ok=True)
    (output / "settings.json").write_text(json.dumps({"checkpoint": str(checkpoint), "groups": groups,
        "conditions": conditions[:groups], "settings": settings, "cfg_scale": 1,
        "noise_level": 0.7, "replay_steps": sorted(replay_steps)}, indent=2))
    print("model and CPU reward ready", flush=True)

    def predict(latent, index, context, grad):
        return pipe.model_fn(dit=pipe.dit, latents=latent.to(torch.bfloat16),
                             context=context, timestep=torch.tensor([sigmas[index] * 1000],
                             device="cuda", dtype=torch.bfloat16),
                             fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=grad)

    @torch.no_grad()
    def restore(state):
        for key, parameter in trainable.items():
            parameter.copy_(state[key])

    statefile = output / "resume.pt"
    group = epoch = cursor = 0
    order = []
    if statefile.exists():
        state = torch.load(statefile, map_location="cpu", weights_only=True)
        restore(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        for param_group in optimizer.param_groups:
            param_group["lr"] = settings["learning_rate"]
        group, update_count, epoch, cursor, order = (state[k] for k in ("group", "updates", "epoch", "cursor", "order"))
        del state
    group_durations = []
    end_reason = "update_target"
    consecutive_skips = 0
    while update_count < groups:
        if cursor >= len(order):
            epoch += 1
            order = json.loads(Path(stream).read_text())
            if not order:
                raise RuntimeError("Empty condition bank")
            if not eval_only:
                random.Random(1124 + epoch).shuffle(order)
            if settings.get("pair_interleave"):
                pairs = [row for row in order if row["people"] == 2]
                solos = [row for row in order if row["people"] == 1]
                assert len(pairs) in (2*len(solos), 2*len(solos)+1)
                order = [row for i, solo in enumerate(solos)
                         for row in (pairs[2*i], pairs[2*i+1], solo)]
                order.extend(pairs[2*len(solos):])
            cursor = 0
            print(f"epoch {epoch}: {len(order)} distinct conditions", flush=True)
        condition = order[cursor]
        reward_model.set_condition(condition)
        cursor += 1
        group += 1
        started = time.monotonic()
        print(f"group {group}/{groups} {condition['image']}", flush=True)
        image = Image.open(root / condition["image"]).convert("RGB").resize((width, height))
        box = tuple(condition["box"])
        assert 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height
        assert reward_model(image, [image, image], box)["reward"] == 0
        with torch.no_grad():
            context = WanVideoUnit_PromptEmbedder().encode_prompt(pipe, condition["prompt"])
            item = pipe.preprocess_image(image).transpose(0, 1)
            first = pipe.vae.encode([item], device="cuda", tiled=True).to(device="cuda", dtype=torch.float32)
        trajectories = []
        rewards = []
        judgments = []
        for sample in range(count):
            seed_base = settings.get("rollout_seed_base", 80000)
            generator = torch.Generator("cuda").manual_seed(seed_base + group * 100 + sample)
            state = torch.randn(shape, generator=generator, device="cuda")
            state[:, :, :1] = first
            trajectory = []
            with torch.no_grad():
                for index, (sigma, next_sigma) in enumerate(zip(sigmas, sigmas[1:])):
                    velocity = predict(state, index, context, False)
                    mean, std = transition(state, velocity, sigma, next_sigma, sigmas[1], 0.7)
                    next_tail = mean + std * torch.randn(mean.shape, generator=generator, device="cuda")
                    if index in replay_steps and not eval_only:
                        trajectory.append((index, state.cpu(), next_tail.cpu(),
                                           float(log_prob(next_tail, mean, std)), mean.cpu(), std))
                    state = torch.cat((first, next_tail), dim=2)
                    assert torch.equal(state[:, :, :1], first)
                video = pipe.vae_output_to_video(pipe.vae.decode(state.bfloat16(), device="cuda", tiled=True))
            assert len(video) == frames
            if eval_only or group <= 2 or group % 100 == 0:
                save_video(video, str(output / f"group{group:03d}_sample{sample + 1}.mp4"), fps=24, quality=6)
            sampled = [video[index] for index in np.linspace(4, frames - 1, 8, dtype=int)]
            try:
                dense_score = getattr(reward_model, "score_full_video", None)
                score = dense_score(image, video, box) if dense_score else reward_model(image, sampled, box)
            except ValueError as error:
                if settings.get("reward_model") not in ("deepseek-flash","deepseek-flash-quality"):
                    raise
                print(f"Skip group {group}: incomplete Flash judgment ({error})", flush=True)
                break
            assert all(math.isfinite(value) for value in score.values())
            rewards.append(score)
            if getattr(reward_model, "raw_judgment", None) is not None:
                judgments.append({"sample": sample+1, "judgment": reward_model.raw_judgment})
            trajectories.append(trajectory)
            print(f"sample {sample + 1}/{count} {score}", flush=True)
        if len(rewards) != count:
            consecutive_skips += 1
            if consecutive_skips >= 5:
                raise RuntimeError("Five consecutive Flash reward groups could not be scored")
            continue
        scores = np.asarray([row["reward"] for row in rewards], dtype=float)
        (output / f"group{group:02d}_rewards.json").write_text(json.dumps(rewards, indent=2))
        if judgments:
            (output / f"group{group:02d}_flash_judgments.json").write_text(json.dumps(judgments, indent=2))
        if eval_only:
            if group == groups:
                return
            continue
        if scores.std() < 1e-5:
            if stream:
                print("Skip group: reward has negligible variation", flush=True)
                consecutive_skips += 1
                if consecutive_skips >= 20:
                    raise RuntimeError("Twenty consecutive reward groups could not produce an update")
                continue
            raise RuntimeError("Reward group has negligible variation; refusing policy update")
        consecutive_skips = 0
        advantage = (scores - scores.mean()) / (scores.std() + 1e-6)
        before = {key: parameter.detach().cpu().clone() for key, parameter in trainable.items()}
        separate_reference = bool(update_count)
        if separate_reference:
            restore(reference)
        ref_means = []
        max_replay_error = 0.0
        try:
            with torch.no_grad():
                for trajectory in trajectories:
                    ref_row = []
                    for idx, state, target, old, old_mean, std in trajectory:
                        if separate_reference:
                            state = state.cuda()
                            mean, _ = transition(state, predict(state, idx, context, False),
                                                 sigmas[idx], sigmas[idx+1], sigmas[1], 0.7)
                            ref_row.append(mean.cpu())
                        else:
                            ref_row.append(old_mean)
                    ref_means.append(ref_row)
        finally:
            if separate_reference:
                restore(before)
        with torch.no_grad():
            for trajectory in trajectories:
                for idx, state, target, old, _, std in trajectory:
                    state = state.cuda()
                    mean, _ = transition(state, predict(state, idx, context, False),
                                         sigmas[idx], sigmas[idx+1], sigmas[1], 0.7)
                    err = abs(float(log_prob(target.cuda(), mean, std)) - old)
                    max_replay_error = max(max_replay_error, err)
        assert max_replay_error < 1e-4, f"Old policy replay mismatch: {max_replay_error}"
        scale = count * len(replay_steps)
        clip = settings["policy_ratio_clip"]
        for optimization_step in range(settings.get("updates_per_group", 1)):
            optimizer.zero_grad(set_to_none=True)
            ratios = []
            for sample, trajectory in enumerate(trajectories):
                for offset, (idx, state, target, old, _, std) in enumerate(trajectory):
                    state = state.cuda()
                    mean, _ = transition(state, predict(state, idx, context, True),
                                         sigmas[idx], sigmas[idx+1], sigmas[1], 0.7)
                    ratio = (log_prob(target.cuda(), mean, std) - old).exp()
                    ratios.append(float(ratio.detach()))
                    pref = float(advantage[sample])
                    policy = -torch.minimum(ratio * pref, ratio.clamp(1 - clip, 1 + clip) * pref)
                    kl = ((mean - ref_means[sample][offset].cuda()) / std).square().mean() / 2
                    loss = (policy + settings["reference_kl_coefficient"] * kl) / scale
                    assert torch.isfinite(loss)
                    loss.backward()
            if optimization_step == 0:
                assert max(abs(ratio - 1) for ratio in ratios) < 2e-4, "Gradient replay changed policy"
            norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            assert float(norm) > 0
            optimizer.step()
            after = {key: parameter.detach().cpu().clone() for key, parameter in trainable.items()}
            changed = sum(not torch.equal(after[key], before[key]) for key in trainable)
            assert changed > 0 and all(torch.isfinite(value).all().item() for value in after.values())
            before = after
            update_count += 1
            print(f"update {update_count} replay_error={max_replay_error:.8f} "
                  f"grad_norm={float(norm):.8f} changed={changed} "
                  f"ratio_range={min(ratios):.6f},{max(ratios):.6f}", flush=True)
        payload = {key: parameter.detach().to(device="cpu", dtype=torch.float32).contiguous()
                   for key, parameter in trainable.items()}
        if stream:
            pending = output / "latest.partial"
            save_file(payload, str(pending))
            pending.replace(output / "latest.safetensors")
            if update_count % 100 == 0:
                snapshot = output / f"update-{update_count:04d}.safetensors"
                if snapshot.exists():
                    snapshot.unlink()
                snapshot.hardlink_to(output / "latest.safetensors")
            if update_count == 1 or update_count % settings.get("resume_interval", 5) == 0 or update_count == groups:
                tmp = output / "resume.partial"
                torch.save(dict(weights=payload, optimizer=optimizer.state_dict(), group=group,
                                updates=update_count, epoch=epoch, cursor=cursor, order=order), tmp)
                tmp.replace(statefile)
            group_durations.append(time.monotonic() - started)
            progress = {"groups_seen": group, "epoch":epoch, "epoch_size":len(order), "source_group":condition["source_group"], "updates": update_count,
                        "last_group_seconds": group_durations[-1],
                        "average_group_seconds": sum(group_durations) / len(group_durations)}
            progress_file = output / "progress.partial"
            progress_file.write_text(json.dumps(progress, indent=2))
            progress_file.replace(output / "progress.json")
        else:
            save_file(payload, str(output / f"update-{update_count:03d}.safetensors"))
    (output / "status.json").write_text(json.dumps({"updates": update_count,
        "end_reason": end_reason, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}, indent=2))
