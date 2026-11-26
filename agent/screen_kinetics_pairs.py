import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import time

import av
import numpy as np
import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.ops import clip_boxes_to_image, nms


SIDE = 320
FRACTIONS = (0.10, 0.30, 0.50, 0.70, 0.90)
PERSON_SCORE = 0.35


def sampled_frames(video, duration):
    frames = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        origin = None
        for frame in container.decode(video=0):
            if frame.time is None:
                continue
            if origin is None:
                origin = frame.time
            position = frame.time - origin
            if position >= duration * FRACTIONS[len(frames)]:
                image = frame.reformat(width=SIDE, height=SIDE, format="rgb24")
                frames.append((round(position, 3), image.to_ndarray()))
            if len(frames) == len(FRACTIONS):
                break
    return frames


def load_frames(root, row):
    try:
        return row, sampled_frames(root / row["video"], row["duration_s"]), None
    except (OSError, av.error.FFmpegError, IndexError, ValueError) as error:
        return row, [], str(error)


class PersonDetector:
    def __init__(self, weights, device):
        self.device = torch.device(device)
        self.model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
        self.model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def predict(self, frames, compare_stock=False):
        if not frames:
            return []
        pixels = torch.from_numpy(np.stack(frames)).to(self.device)
        inputs = pixels.permute(0, 3, 1, 2).float().div_(255)
        images, _ = self.model.transform(list(inputs), None)
        features = list(self.model.backbone(images.tensors).values())
        predictions = self.model.head(features)
        anchors = self.model.anchor_generator(images, features)
        probabilities = predictions["cls_logits"].softmax(dim=-1)[..., 1]
        results = []
        for index, scores in enumerate(probabilities):
            keep = scores >= PERSON_SCORE
            scores = scores[keep]
            offsets = predictions["bbox_regression"][index][keep]
            boxes = self.model.box_coder.decode_single(offsets, anchors[index][keep])
            boxes = clip_boxes_to_image(boxes, images.image_sizes[index])
            valid = nms(boxes, scores, self.model.nms_thresh)
            results.append(torch.column_stack((boxes[valid], scores[valid])).cpu().tolist())
        if compare_stock:
            for found, standard in zip(results, self.model(list(inputs))):
                keep = (standard["labels"] == 1) & (standard["scores"] >= PERSON_SCORE)
                expected = torch.column_stack((standard["boxes"][keep], standard["scores"][keep])).cpu().numpy()
                np.testing.assert_allclose(
                    np.asarray(found).reshape(-1, 5), expected, rtol=2e-4, atol=2e-3,
                )
        return results


def measure_frame(time_s, detections):
    people = []
    for x1, y1, x2, y2, score in detections:
        x1, y1, x2, y2 = (value / SIDE for value in (x1, y1, x2, y2))
        width, height = x2 - x1, y2 - y1
        if width * height >= 0.022 and height >= 0.20:
            people.append(((x1, y1, x2, y2), score))
    people.sort(key=lambda person: (person[0][0] + person[0][2]) / 2)
    separated = False
    if len(people) == 2:
        left, right = [item[0] for item in people]
        left_center = (left[0] + left[2]) / 2
        right_center = (right[0] + right[2]) / 2
        overlap_width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
        overlap_height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
        overlap = overlap_width * overlap_height
        union = sum((box[2] - box[0]) * (box[3] - box[1]) for box in (left, right)) - overlap
        separated = right_center - left_center >= 0.08 and overlap / union <= 0.35
    return {
        "time_s": time_s,
        "people": len(people),
        "left_right_separable": separated,
        "boxes_ltr_normalized": [[round(v, 4) for v in box] for box, _ in people],
        "scores_ltr": [round(score, 4) for _, score in people],
    }


def evaluate_batch(group, detector, compare_stock):
    frames = [image for _, observations, _ in group for _, image in observations]
    detections = iter(detector.predict(frames, compare_stock))
    for row, observations, error in group:
        measurements = [measure_frame(time_s, next(detections)) for time_s, _ in observations]
        matches = sum(frame["left_right_separable"] for frame in measurements)
        crowd = any(frame["people"] > 2 for frame in measurements)
        if error:
            status = "decode_error"
        elif len(measurements) == len(FRACTIONS) and matches >= 4 and not crowd:
            status = "candidate"
        elif matches >= 2:
            status = "needs_review"
        else:
            status = "not_selected"
        yield {
            **row, "pair_status": status, "separable_frames": matches,
            "anchor": next((frame for frame in measurements if frame["left_right_separable"]), None),
            "samples": measurements, "decode_error": error,
            "action_role_status": "needs_review",
        }


def batches(rows, group_size, workers, root):
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(rows), group_size):
            pending.append([pool.submit(load_frames, root, row) for row in rows[start:start + group_size]])
            if len(pending) == 3:
                yield [future.result() for future in pending.popleft()]
        while pending:
            yield [future.result() for future in pending.popleft()]


def run(args):
    torch.set_num_threads(min(4, args.workers))
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.manifest.read_bytes()
    rows = [
        row for line in raw.splitlines() if line
        and (row := json.loads(line))["meets_media_gate"]
        and not row.get("holdout_source_overlap")
    ]
    random.Random(42).shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]
    fingerprint = hashlib.sha256(raw).hexdigest() + f":{args.limit}:v1"
    with sqlite3.connect(args.output / "progress.sqlite3") as database:
        database.execute("PRAGMA journal_mode=WAL")
        database.execute("CREATE TABLE IF NOT EXISTS config (fingerprint TEXT)")
        database.execute("CREATE TABLE IF NOT EXISTS result (video TEXT PRIMARY KEY, status TEXT, report TEXT)")
        saved = database.execute("SELECT fingerprint FROM config").fetchone()
        if saved is None:
            database.execute("INSERT INTO config VALUES (?)", (fingerprint,))
            database.commit()
        elif saved[0] != fingerprint:
            raise ValueError("Manifest or filter settings changed. Use another output directory.")
        counts = Counter(dict(database.execute("SELECT status, COUNT(*) FROM result GROUP BY status")))
        processed = {video for (video,) in database.execute("SELECT video FROM result")}
        todo = [row for row in rows if row["video"] not in processed]
        print(f"device={args.device} eligible={len(rows)} already_processed={len(processed)}", flush=True)
        started = time.monotonic()
        if todo:
            detector = PersonDetector(args.weights, args.device)
            for batch_index, group in enumerate(batches(todo, args.group_size, args.workers, args.root), 1):
                reports = list(evaluate_batch(group, detector, args.compare_stock))
                with database:
                    database.executemany(
                        "INSERT INTO result VALUES (?, ?, ?)",
                        [(item["video"], item["pair_status"], json.dumps(item)) for item in reports],
                    )
                counts.update(item["pair_status"] for item in reports)
                if batch_index == 1 or batch_index % 5 == 0 or sum(counts.values()) == len(rows):
                    print(f"{sum(counts.values())}/{len(rows)} {dict(counts)} elapsed_s={time.monotonic() - started:.1f}", flush=True)
        for status in ("candidate", "needs_review"):
            path = args.output / f"{status}.jsonl"
            temporary = path.with_suffix(".part")
            with temporary.open("w", encoding="utf-8") as handle:
                for report, in database.execute("SELECT report FROM result WHERE status=? ORDER BY video", (status,)):
                    handle.write(report + "\n")
            temporary.replace(path)
        summary = args.output / "summary.json"
        staging = summary.with_suffix(".part")
        staging.write_text(json.dumps({"eligible": len(rows), "results": dict(counts)}, indent=2) + "\n")
        staging.replace(summary)
        (args.output / "COMPLETE").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find videos with two visually separable people in sampled frames.")
    parser.add_argument("--root", type=Path, required=True, help="Root for relative video paths in the manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--compare-stock", action="store_true")
    run(parser.parse_args())
