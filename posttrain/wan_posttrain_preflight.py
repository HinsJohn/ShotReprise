import argparse
import csv
import json
import math
from pathlib import Path


def check(root, config):
    reports = {}
    video_hashes = set()
    for key in ("train_manifest", "val_manifest"):
        with (root / config[key]).open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert rows, f"{key} is empty"
        for row in rows:
            assert (root / config["data_root"] / row["video"]).is_file(), row["video"]
            digest = row["source_sha256"]
            assert digest not in video_hashes, f"Duplicate source hash: {digest}"
            video_hashes.add(digest)
        reports[key] = len(rows)
    model = root / config["base_model"]
    reports["base_model_files_present"] = (
        len(list(model.glob("diffusion_pytorch_model-*.safetensors"))) == 3
        and all((model / name).is_file() for name in ("models_t5_umt5-xxl-enc-bf16.pth", "Wan2.2_VAE.pth"))
    )
    status = root / config["sft_status"]
    reports["sft_checkpoint_ready"] = ((root / config["sft_checkpoint"]).is_file()
                                       and status.is_file()
                                       and json.loads(status.read_text())["exit_code"] == 0)
    reports["appearance_weights_verified"] = (root / config["reward"]["appearance_model"] / "ready").is_file()
    reports["identity_split_verified"] = config["identity_disjoint_verified"]
    reports["online_backend"] = config["online_smoke"]["backend_status"]
    return reports


def score(root, config, images):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    directory = root / config["reward"]["appearance_model"]
    if not (directory / "ready").is_file() or len(images) < 2:
        raise ValueError("Need verified weights, one reference crop and at least one post-first-frame crop")
    torch.set_num_threads(2)
    processor = AutoImageProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).eval()
    crops = []
    for path in images:
        with Image.open(path) as image:
            crops.append(image.convert("RGB"))
    with torch.inference_mode():
        vectors = model(**processor(images=crops, return_tensors="pt")).last_hidden_state[:, 0]
        vectors = torch.nn.functional.normalize(vectors.float(), dim=-1)
        scores = (vectors[1:] @ vectors[0]).tolist()
    assert all(math.isfinite(value) for value in scores)
    return {"cosine_per_crop": scores, "mean": sum(scores) / len(scores), "worst": min(scores)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--score-crops", nargs="+", type=Path, metavar="IMAGE")
    args = parser.parse_args()
    config = json.loads((args.root / "posttrain" / "wan_i2v_posttrain.json").read_text())
    report = score(args.root, config, args.score_crops) if args.score_crops else check(args.root, config)
    print(json.dumps(report, indent=2))
