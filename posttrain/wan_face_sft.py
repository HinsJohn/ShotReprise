import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
from safetensors.torch import save_file
import torch

from wan_face_data import FPS, FRAMES, HEIGHT, WIDTH, train_frames


def face_regions(samples, frame):
    for left, right in zip(samples, samples[1:]):
        if frame == left["frame"]:
            return left["boxes"]
        if left["frame"] < frame < right["frame"]:
            fraction = (frame - left["frame"]) / (right["frame"] - left["frame"])
            return [[a + (b-a) * fraction for a, b in zip(before, after)]
                    for before, after in zip(left["boxes"], right["boxes"])]
    return samples[-1]["boxes"] if frame == samples[-1]["frame"] else []


def face_weights(samples, time_steps, height, width, per_role=False):
    role_count = max((len(sample["boxes"]) for sample in samples), default=0) if per_role else 1
    mask = torch.zeros((max(1, role_count), time_steps, height, width), dtype=torch.float32)
    for index in range(time_steps):
        faces = face_regions(samples, (index+1)*4)
        for role, (x1, y1, x2, y2) in enumerate(faces):
            margin_x, margin_y = (x2-x1)*0.12, (y2-y1)*0.14
            left = max(0, math.floor((x1-margin_x)*width))
            right = min(width, math.ceil((x2+margin_x)*width))
            top = max(0, math.floor((y1-margin_y)*height))
            bottom = min(height, math.ceil((y2+margin_y)*height))
            area = (right-left)*(bottom-top)
            if area > 0:
                if per_role:
                    mask[role, index, top:bottom, left:right] += 1.0 / area
                else:
                    mask[0, index, top:bottom, left:right] += 1.0 / (area*len(faces))
    return mask if per_role else mask[0]


def weighted_flow_loss(pipe, face_samples, face_weight, robust_faces=False, **inputs):
    if "first_frame_latents" not in inputs:
        raise RuntimeError("The I2V first-frame latent conditioning is missing.")
    size = len(pipe.scheduler.timesteps)
    start = int(inputs.get("min_timestep_boundary", 0)*size)
    end = int(inputs.get("max_timestep_boundary", 1)*size)
    step = torch.randint(start, end, (1,))
    timestep = pipe.scheduler.timesteps[step].to(dtype=pipe.torch_dtype, device=pipe.device)
    clean = inputs["input_latents"]
    noise = torch.randn_like(clean)*inputs.get("noise_scale", 1.0)
    inputs["latents"] = pipe.scheduler.add_noise(clean, noise, timestep)
    inputs["latents"][:, :, :1] = inputs["first_frame_latents"]
    target = pipe.scheduler.training_target(clean, noise, timestep)
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    prediction = pipe.model_fn(**models, **inputs, timestep=timestep)
    residual = prediction[:, :, 1:].float()-target[:, :, 1:].float()
    error = residual.square()
    global_loss = error.mean()
    weights = face_weights(face_samples, *error.shape[-3:]).to(error.device)
    face_loss = (error.mean(dim=(0, 1))*weights).sum()/weights.sum().clamp_min(1.0)
    objective = face_loss
    if robust_faces and torch.is_grad_enabled():
        robust_error = 2*torch.nn.functional.smooth_l1_loss(
            residual, torch.zeros_like(residual), reduction="none").mean(dim=(0, 1))
        roles = face_weights(face_samples, *error.shape[-3:], per_role=True).to(error.device)
        area = roles.sum(dim=(1, 2, 3))
        role_loss = (roles*robust_error).sum(dim=(1, 2, 3))/area.clamp_min(1.0)
        objective = .5*(role_loss.sum()/(area>0).sum().clamp_min(1)+role_loss.max())
    loss = pipe.scheduler.training_weight(timestep)*(global_loss + face_weight*objective)
    return loss, global_loss.detach(), face_loss.detach()


def checkpoint(trainer, path):
    weights = {key.removeprefix("pipe.dit."): value.detach().cpu().contiguous()
               for key, value in trainer.named_parameters() if value.requires_grad}
    if not weights or any("lora_" not in key for key in weights):
        raise RuntimeError("The training checkpoint must contain only the DiT LoRA.")
    temporary = path.with_suffix(".tmp")
    save_file(weights, temporary)
    temporary.replace(path)


def sample(root, row):
    return {"prompt": row["prompt"], "video": train_frames(root/row["video"], row["start_frame"], row.get("crop")),
            "face_samples": row["face_samples"]}


def build_trainer(root, init, face_weight, robust_faces=False):
    root = root.resolve()
    diffsynth = root/"DiffSynth-Studio"
    sys.path[:0] = [str(diffsynth), str(diffsynth/"examples/wanvideo/model_training")]
    from train import WanTrainingModule

    class FaceWan(WanTrainingModule):
        def get_pipeline_inputs(self, data):
            shared, positive, negative = super().get_pipeline_inputs(data)
            shared["face_samples"] = data["face_samples"]
            return shared, positive, negative

    model = root/"models/Wan2.2-TI2V-5B"
    shards = sorted(str(path) for path in model.glob("diffusion_pytorch_model-*.safetensors"))
    if len(shards) != 3 or not init.is_file():
        raise ValueError("Wan weights or the warm-start LoRA are missing.")
    trainer = FaceWan(
        model_paths=json.dumps([shards, str(model/"models_t5_umt5-xxl-enc-bf16.pth"),
                                str(model/"Wan2.2_VAE.pth")]),
        tokenizer_path=str(model/"google/umt5-xxl"), device="cuda", task="sft",
        lora_base_model="dit", lora_target_modules="q,k,v,o,ffn.0,ffn.2", lora_rank=32,
        lora_checkpoint=str(init), extra_inputs="input_image", use_gradient_checkpointing=True,
    )
    trainer.task_to_loss["sft"] = lambda pipe, shared, positive, negative: weighted_flow_loss(
        pipe, face_weight=face_weight, robust_faces=robust_faces, **shared, **positive,
    )
    return trainer


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("The Wan LoRA run needs a GPU.")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    dual = [row for row in rows if row["split"] == "train" and row["people"] == 2]
    solo = [row for row in rows if row["split"] == "train" and row["people"] == 1]
    validation = [row for row in rows if row["split"] == "val"]
    if not dual or not validation:
        raise ValueError("Need filtered two-person training clips and a separate validation split.")
    if {row["group"] for row in dual + solo} & {row["group"] for row in validation}:
        raise ValueError("A source video group overlaps the validation split.")
    for group in (dual, solo, validation):
        rng.shuffle(group)
    train = dual + solo[:max(1, len(dual)//2)]
    rng.shuffle(train)
    train = train[:args.max_steps]
    total_steps = len(train)*args.epochs
    held_out = [row for row in validation if row["people"] == 2][:args.val_dual]
    held_out += [row for row in validation if row["people"] == 1][:2]
    args.output.mkdir(exist_ok=False, parents=True)
    settings = {"train_dual":sum(row["people"]==2 for row in train), "train_solo":sum(row["people"]==1 for row in train),
                "steps":total_steps,"epochs":args.epochs,"validation":len(held_out), "warm_start":str(args.init), "lr":args.lr,
                "face_weight":args.face_weight,"robust_faces":args.robust_faces,
                "frames":FRAMES,"fps":FPS,"size":[WIDTH,HEIGHT],"seed":args.seed}
    (args.output/"settings.json").write_text(json.dumps(settings, indent=2)+"\n")
    print(json.dumps(settings), flush=True)
    trainer = build_trainer(args.root, args.init, args.face_weight, args.robust_faces)
    trainable = [value for value in trainer.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def validate():
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(args.seed+1)
            measurements = [tuple(float(value) for value in trainer(sample(args.root, row))) for row in held_out]
        return [sum(values)/len(values) for values in zip(*measurements)]

    started = time.monotonic()
    with (args.output/"metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "split", "total_loss", "global_mse", "face_mse", "seconds", "peak_gib"))
        def log(step, phase, metrics):
            elapsed = time.monotonic()-started
            depth = torch.cuda.max_memory_reserved()/2**30
            writer.writerow([step, phase, *metrics, round(elapsed,2), round(depth,2)])
            stream.flush()
            epoch = (step-1)//len(train)+1 if step else 0
            print(f"{phase} step={step}/{total_steps} epoch={epoch}/{args.epochs} loss={metrics[0]:.5f} full={metrics[1]:.5f} "
                  f"face={metrics[2]:.5f} elapsed={elapsed:.1f}s peak={depth:.2f}GiB", flush=True)
        log(0, "val", validate())
        def epoch_rows():
            for epoch in range(args.epochs):
                if epoch:
                    rng.shuffle(train)
                yield from train

        for step, row in enumerate(epoch_rows(),1):
            optimizer.zero_grad(set_to_none=True)
            loss, full, face = trainer(sample(args.root, row))
            if not torch.isfinite(loss).all():
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            log(step, "train", [float(loss.detach()), float(full), float(face)])
            at_checkpoint = step % args.save_every == 0 or step % len(train) == 0
            if step == 1 or at_checkpoint:
                checkpoint(trainer, args.output/f"step-{step:04d}.safetensors")
            if at_checkpoint:
                log(step, "val", validate())
    (args.output/"complete.json").write_text(json.dumps({"steps":total_steps, "epochs":args.epochs,
                                                         "wall_seconds":time.monotonic()-started})+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--val-dual", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--face-weight", type=float, default=0.20)
    parser.add_argument("--robust-faces", action="store_true")
    parser.add_argument("--seed", type=int, default=104)
    run(parser.parse_args())
