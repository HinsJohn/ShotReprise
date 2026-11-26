import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time

import av
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import Sam2Model, Sam2Processor


SLOT_WIDTH = 416
CANVAS_HEIGHT = 480
MIN_MASK_SCORE = 0.56
MIN_PAIR_HEIGHT_RATIO = 0.60


def write_jsonl(path, rows):
    partial = path.with_suffix(".part")
    partial.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    partial.replace(path)


def reference_key(row):
    path = Path(row["video"])
    return Path(row["source_split"]) / path.parent.name / path.stem


def choose_frames(row):
    observations = [sample for sample in row["samples"] if sample["left_right_separable"]]

    def rank(frame):
        boxes = frame["boxes_ltr_normalized"]
        heights = [box[3] - box[1] for box in boxes]
        smallest_height = min(heights)
        height_ratio = smallest_height / max(heights)
        edge_touches = sum(box[0] < .015 or box[1] < .015 or box[2] > .985 or box[3] > .985 for box in boxes)
        return min(frame["scores_ltr"]) + .34 * smallest_height + .16 * height_ratio - .10 * edge_touches

    return sorted(observations, key=rank, reverse=True)[:3]


def extract_frames(path, frame_specs):
    wanted = sorted(frame_specs, key=lambda frame: frame["time_s"])
    frames = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        origin = None
        for decoded in container.decode(video=0):
            if decoded.time is None:
                continue
            if origin is None:
                origin = decoded.time
            time_s = decoded.time - origin
            if time_s + .0006 < wanted[0]["time_s"]:
                continue
            image = decoded.to_image()
            image.thumbnail((960, 960), Image.Resampling.LANCZOS)
            frames[wanted.pop(0)["time_s"]] = image
            if not wanted:
                break
    return [(frames[frame["time_s"]], frame) for frame in frame_specs if frame["time_s"] in frames]


def prepare(row, base):
    try:
        return row, extract_frames(base / row["video"], choose_frames(row)), None
    except (OSError, av.error.FFmpegError, ValueError, IndexError) as error:
        return row, [], str(error)


def image_boxes(image, metadata):
    width, height = image.size
    return [[x1 * width, y1 * height, x2 * width, y2 * height]
            for x1, y1, x2, y2 in metadata["boxes_ltr_normalized"]]


def box_region(box, shape, margin):
    height, width = shape
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return (slice(max(0, int(y1 - dy)), min(height, int(np.ceil(y2 + dy)))),
            slice(max(0, int(x1 - dx)), min(width, int(np.ceil(x2 + dx)))))


def person_masks(logits, scores, box):
    region = box_region(box, logits.shape[-2:], .12)
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    candidates = []
    for raw, score in zip(logits, scores):
        if score < MIN_MASK_SCORE:
            continue
        binary = (raw > 0).astype(np.uint8)
        count, components, stats, _ = cv2.connectedComponentsWithStats(binary)
        if count <= 1:
            continue
        component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[component, cv2.CC_STAT_AREA])
        mask = components == component
        retained = mask[region].sum() / area
        occupied = area / box_area
        if retained < .84 or not .15 <= occupied <= 1.20:
            continue
        left, top, width, height = (int(x) for x in stats[component, :4])
        if width < .40 * (box[2] - box[0]) or height < .64 * (box[3] - box[1]):
            continue
        image_height, image_width = mask.shape
        boundary = left <= 2 or top <= 2 or left + width >= image_width - 2 or top + height >= image_height - 2
        quality = float(score) + .22 * retained - .08 * boundary
        candidates.append({
            "mask": mask, "area": area, "quality": quality,
            "bounds": (left, top, left + width, top + height),
            "model_score": round(float(score), 4), "source_edge_touch": boundary,
        })
    return candidates


def pair_masks(logits, scores, boxes):
    left, right = [person_masks(person, quality, box) for person, quality, box in zip(logits, scores, boxes)]
    pairs = []
    for first in left:
        for second in right:
            overlap = (first["mask"] & second["mask"]).sum() / min(first["area"], second["area"])
            heights = [person["bounds"][3] - person["bounds"][1] for person in (first, second)]
            if overlap <= .10 and min(heights) / max(heights) >= MIN_PAIR_HEIGHT_RATIO:
                pairs.append((first["quality"] + second["quality"] - overlap, first, second, round(float(overlap), 4)))
    return max(pairs, key=lambda pair: pair[0])[1:] if pairs else None


def cutout(image, person):
    mask = (person["mask"].astype(np.uint8) * 255)
    alpha = Image.fromarray(cv2.GaussianBlur(mask, (3, 3), .56))
    x1, y1, x2, y2 = person["bounds"]
    bounds = (max(0, x1 - 2), max(0, y1 - 2), min(image.width, x2 + 2), min(image.height, y2 + 2))
    crop = image.crop(bounds).convert("RGBA")
    crop.putalpha(alpha.crop(bounds))
    return crop


def white_references(image, left, right):
    crops = [cutout(image, person) for person in (left, right)]
    scale = min((CANVAS_HEIGHT - 36) / max(crop.height for crop in crops),
                (SLOT_WIDTH - 36) / max(crop.width for crop in crops))
    tiles = []
    for crop in crops:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (SLOT_WIDTH, CANVAS_HEIGHT), "white")
        point = ((SLOT_WIDTH - crop.width) // 2, CANVAS_HEIGHT - 18 - crop.height)
        tile.paste(crop, point, crop)
        tiles.append(tile)
    stitched = Image.new("RGB", (2 * SLOT_WIDTH, CANVAS_HEIGHT), "white")
    for index, tile in enumerate(tiles):
        stitched.paste(tile, (index * SLOT_WIDTH, 0))
    return tiles[0], tiles[1], stitched


class Segmenter:
    def __init__(self, model_dir):
        self.processor = Sam2Processor.from_pretrained(model_dir, local_files_only=True)
        self.model = Sam2Model.from_pretrained(model_dir, local_files_only=True).eval().to("cuda")

    @torch.inference_mode()
    def segment(self, frames):
        images = [image for image, _ in frames]
        boxes = [image_boxes(image, details) for image, details in frames]
        inputs = self.processor(images=images, input_boxes=boxes, return_tensors="pt")
        sizes = inputs.pop("original_sizes")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(**inputs.to("cuda"), multimask_output=True)
        raw = outputs.pred_masks.float().cpu()
        logits = self.processor.post_process_masks(raw, sizes, binarize=False)
        scores = outputs.iou_scores.float().cpu().numpy()
        return [pair_masks(tensor.numpy(), quality, regions) for tensor, quality, regions in zip(logits, scores, boxes)]


def save_pair(output, row, frame, masks, fingerprint):
    image, source = frame
    left, right, overlap = masks
    folder = output / "samples" / reference_key(row)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".reference-") as temp:
        staged = Path(temp) / "sample"
        staged.mkdir()
        left_image, right_image, stitched = white_references(image, left, right)
        for filename, pixels in (("left.png", left_image), ("right.png", right_image), ("stitched.png", stitched)):
            pixels.save(staged / filename)
        image.save(staged / "source_frame.jpg", quality=91)
        relative = folder.relative_to(output)
        heights = [person["bounds"][3] - person["bounds"][1] for person in (left, right)]
        record = {
            "source_video": row["video"], "source_video_id": row["source_video_id"],
            "split": row["source_split"], "clip_action": row["action"],
            "reference_time_s": source["time_s"],
            "boxes_ltr_normalized": source["boxes_ltr_normalized"],
            "mask_confidence_ltr": [left["model_score"], right["model_score"]],
            "masks_touch_source_edge_ltr": [left["source_edge_touch"], right["source_edge_touch"]],
            "mask_height_ratio": round(min(heights) / max(heights), 4),
            "mask_overlap_ratio": overlap,
            "left_reference": str(relative / "left.png"),
            "right_reference": str(relative / "right.png"),
            "stitched_reference": str(relative / "stitched.png"),
            "source_frame": str(relative / "source_frame.jpg"),
            "action_role_status": "needs_review",
            "pipeline_fingerprint": fingerprint,
        }
        (staged / "reference.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        staged.replace(folder)
    return record


def build_group(prepared, segmenter, output, fingerprint):
    pending = [(row, frames) for row, frames, _ in prepared if frames]
    records = []
    review = [{"video": row["video"], "reason": error or "reference_frames_missing"}
              for row, frames, error in prepared if not frames]
    for index in range(3):
        if not pending:
            break
        active = [(row, frames) for row, frames in pending if index < len(frames)]
        review.extend({"video": row["video"], "reason": "pair_masks_failed"}
                      for row, frames in pending if index >= len(frames))
        if not active:
            break
        results = segmenter.segment([frames[index] for _, frames in active])
        pending = []
        for (row, frames), pair in zip(active, results):
            if pair is None:
                pending.append((row, frames))
            else:
                records.append(save_pair(output, row, frames[index], pair, fingerprint))
    else:
        review.extend({"video": row["video"], "reason": "pair_masks_failed"} for row, _ in pending)
    return records, review


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    raw = args.manifest.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line]
    rows.sort(key=lambda row: (row["source_split"] != "train", -row["separable_frames"], row["video"]))
    if args.smoke:
        groups = {}
        for row in rows:
            groups.setdefault(row["action"], row)
        rows = list(groups.values())
    fingerprint = hashlib.sha256(raw).hexdigest() + f":sam2.1:2:{args.smoke}"
    args.output.mkdir(parents=True, exist_ok=True)
    records, review, todo = [], [], []
    for row in rows:
        meta = args.output / "samples" / reference_key(row) / "reference.json"
        if meta.is_file():
            prior = json.loads(meta.read_text(encoding="utf-8"))
            if prior["pipeline_fingerprint"] != fingerprint:
                raise ValueError(f"Output was produced with a different input: {meta}")
            records.append(prior)
        else:
            todo.append(row)
    started = time.monotonic()
    print(f"clips={len(rows)} resume={len(records)} pending={len(todo)}", flush=True)
    if todo:
        segmenter = Segmenter(args.model)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for first in range(0, len(todo), args.batch):
                group = list(pool.map(lambda row: prepare(row, args.root), todo[first:first + args.batch]))
                accepted, pending = build_group(group, segmenter, args.output, fingerprint)
                records.extend(accepted)
                review.extend(pending)
                print(f"done={len(records)+len(review)}/{len(rows)} accepted={len(records)} review={len(review)}", flush=True)
    write_jsonl(args.output / "manifest.jsonl", records)
    write_jsonl(args.output / "review.jsonl", review)
    summary = {
        "clips": len(rows), "reference_pairs": len(records), "needs_review": len(review),
        "pairs_by_split": dict(Counter(row["split"] for row in records)),
        "seconds": round(time.monotonic() - started, 1),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "COMPLETE").touch()
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
