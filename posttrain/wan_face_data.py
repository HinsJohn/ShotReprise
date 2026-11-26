import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random
import sqlite3
import threading

import cv2
import numpy as np
from PIL import Image, ImageOps


WIDTH, HEIGHT, FRAMES, FPS = 832, 480, 49, 24
SAMPLES = range(0, FRAMES, 8)
PAIR_ROOT = Path("data/character/two_person")
PRIOR_ROOT = Path("data/character/humanvid_ue")
FACE_MODELS = Path("posttrain/rewards/opencv_faces")
YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
DETECTION_SIZE = (640, 368)
worker = threading.local()


def frames_at(capture, start, indexes, crop=None):
    offsets = [round(index * capture.get(cv2.CAP_PROP_FPS) / FPS) for index in indexes]
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    wanted = set(offsets)
    decoded = {}
    for offset in range(offsets[-1] + 1):
        if not capture.grab():
            raise ValueError("A selected frame could not be decoded.")
        if offset in wanted:
            ok, bgr = capture.retrieve()
            if not ok:
                raise ValueError("A selected frame could not be retrieved.")
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            image = ImageOps.fit(image, (WIDTH, HEIGHT), method=Image.Resampling.BICUBIC)
            decoded[offset] = (image.crop(crop).resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
                               if crop else image)
    return [decoded[offset] for offset in offsets]


def train_frames(path, start, crop=None):
    capture = cv2.VideoCapture(str(path))
    try:
        return frames_at(capture, start, range(FRAMES), crop)
    finally:
        capture.release()


def face_models(root):
    if not hasattr(worker, "detector"):
        worker.detector = cv2.FaceDetectorYN.create(str(root/FACE_MODELS/YUNET), "", DETECTION_SIZE, 0.76, 0.3, 100)
        worker.recognizer = cv2.FaceRecognizerSF.create(str(root/FACE_MODELS/SFACE), "")
    return worker.detector, worker.recognizer


def detect_faces(image, detector):
    bgr = cv2.cvtColor(np.asarray(image.resize(DETECTION_SIZE, Image.Resampling.BILINEAR)), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, found = detector.detect(bgr)
    faces = []
    if found is None:
        return bgr, faces
    width, height = DETECTION_SIZE
    for landmarks in found:
        x, y, w, h = landmarks[:4]
        x1, y1, x2, y2 = max(0, int(x)), max(0, int(y)), min(width, int(x+w)), min(height, int(y+h))
        if (x2-x1)*WIDTH/width < 34 or (y2-y1)*HEIGHT/height < 34:
            continue
        crop = gray[y1:y2, x1:x2]
        sharpness = cv2.Laplacian(crop, cv2.CV_64F).var()
        if sharpness >= 18 and crop.std() >= 18:
            faces.append(([x1/width, y1/height, x2/width, y2/height],
                          sharpness, round((x2-x1)*WIDTH/width), landmarks))
    return bgr, sorted(faces, key=lambda face: face[0][0] + face[0][2])


def evaluate_window(capture, row, detector, recognizer, start):
    images = frames_at(capture, start, SAMPLES)
    count = row["people"]
    checked = [detect_faces(image, detector) for image in images]
    detections = [found for _, found in checked]
    complete = [len(found) == count for found in detections]
    if not complete[0] or sum(complete) < 4:
        return None
    populated = [found for found, good in zip(detections, complete) if good]
    for prev, curr in zip(populated, populated[1:]):
        if any(abs(a[0][0] - b[0][0]) > 0.16 or abs(a[0][1] - b[0][1]) > 0.15
               for a, b in zip(prev, curr)):
            return None
    if count == 2 and any(found[1][0][0] - found[0][0][0] < 0.115 for found in populated):
        return None
    small = np.stack([np.asarray(image.resize((112, 64))).astype(np.float32) for image in images])
    change = np.abs(small[1:] - small[:-1]).mean(axis=(1, 2, 3)) / 255
    if change.mean() < 0.006 or change.max() > 0.21:
        return None
    similarities = []
    reference = None
    for (bgr, found), good in zip(checked, complete):
        if not good:
            continue
        features = [recognizer.feature(recognizer.alignCrop(bgr, person[3])).flatten() for person in found]
        features = np.stack(features)
        features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
        if reference is None:
            reference = features
            continue
        similarity = reference @ features.T
        diagonal = np.diag(similarity)
        if diagonal.min() < .34 or (count == 2 and min(diagonal[0]-similarity[0,1], diagonal[1]-similarity[1,0]) < .10):
            return None
        similarities.extend(diagonal.tolist())
    return {
        **row, "start_frame": start,
        "face_samples": [{"frame": frame, "boxes": [item[0] for item in found] if good else []}
                         for frame, found, good in zip(SAMPLES, detections, complete)],
        "visible_samples": sum(complete),
        "min_face_px": min(item[2] for found in populated for item in found),
        "median_face_sharpness": round(float(np.median([item[1] for found in populated for item in found])), 1),
        "sample_motion": round(float(change.mean()), 4),
        "min_face_similarity": round(min(similarities), 4),
    }


def inspect(root, row):
    path = root / row["video"]
    if not path.is_file():
        return None
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        available = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 15 <= fps <= 65 or available <= round((FRAMES - 1) * fps / FPS):
            return None
        maximum = available - 1 - round((FRAMES - 1) * fps / FPS)
        starts = (round(row["anchor_s"] * fps) - round(fps * 0.5), maximum // 2, maximum // 4)
        detector, recognizer = face_models(root)
        options = list(dict.fromkeys(max(0, min(start, maximum)) for start in starts))
        for start in options:
            found = evaluate_window(capture, row, detector, recognizer, start)
            if found is not None:
                return found
    except (ValueError, cv2.error):
        return None
    finally:
        capture.release()
    return None


def candidates(root):
    parent = root / PAIR_ROOT / "kinetics-interaction"
    original = {row["video"]: row for line in (parent/"video_manifest.jsonl").read_text().splitlines()
                if (row := json.loads(line))["meets_media_gate"] and not row["holdout_source_overlap"]}
    categories = {}
    with sqlite3.connect(f"file:{parent/'pair_filter/progress.sqlite3'}?mode=ro", uri=True) as db:
        previous = {video: (state, json.loads(raw).get("anchor"))
                    for video, state, raw in db.execute("select video,status,report from result where status in ('candidate','needs_review')")}
    for video, row in original.items():
        if row["width"] < 512 or row["height"] < 288:
            continue
        state, anchor = previous.get(video, ("other", None))
        anchor = anchor or {"time_s": row["duration_s"]*0.45}
        action = row["action"]
        key = "dual_val" if row["source_split"] == "val" else f"dual_{state}"
        categories.setdefault(key, []).append({
            "video": str(PAIR_ROOT/video), "group": "kinetics:"+row["source_video_id"],
            "people": 2, "split": "val" if key == "dual_val" else "train",
            "anchor_s": anchor["time_s"], "action": action,
            "prompt": f"Two people in the scene. The visible activity is {action}.",
        })
    for part, key in (("train", "solo_train"), ("val", "solo_val")):
        with (root/"outputs/sft400_pilot"/f"{part}.csv").open(newline="", encoding="utf-8-sig") as stream:
            categories[key] = [{
                "video": str(PRIOR_ROOT/row["video"]), "group": "humanvid:"+row["source_video_id"], "people": 1,
                "split": part, "anchor_s": 1.0, "action": "", "prompt": row["prompt"],
            } for row in csv.DictReader(stream)]
    return categories


def select(root, output, max_dual, max_solo, workers):
    cv2.setNumThreads(1)
    face_models(root)
    rng = random.Random(104)
    pools = candidates(root)
    targets = (("dual_val", 14), ("solo_val", 8), ("dual_candidate", max_dual),
               ("dual_needs_review", max_dual), ("dual_other", max_dual), ("solo_train", max_solo))
    output.mkdir(parents=True, exist_ok=False)
    outfile = output / "selected.jsonl"
    chosen = set()
    totals = Counter()
    scanned = Counter()
    holdout_groups = {row["group"] for key in ("dual_val", "solo_val") for row in pools.get(key, ())}
    with ThreadPoolExecutor(max_workers=workers) as pool, outfile.open("w", encoding="utf-8") as stream:
        for key, limit in targets:
            rows = pools.get(key, [])
            rng.shuffle(rows)
            counter_key = (rows[0]["split"], rows[0]["people"]) if rows else None
            for start in range(0, len(rows), workers * 2):
                if totals[counter_key] >= limit:
                    break
                batch = [row for row in rows[start:start+workers*2]
                         if row["group"] not in chosen and (row["split"] == "val" or row["group"] not in holdout_groups)]
                scanned[key] += len(batch)
                for selected in pool.map(lambda row: inspect(root, row), batch):
                    if selected is None or selected["group"] in chosen or totals[counter_key] >= limit:
                        continue
                    chosen.add(selected["group"])
                    totals[counter_key] += 1
                    stream.write(json.dumps(selected, ensure_ascii=False) + "\n")
                    stream.flush()
                if start % (workers * 12) == 0:
                    print(key, "scanned", scanned[key], "selected", totals[counter_key], flush=True)
            print(key, "scanned", scanned[key], "pool total selected", totals[counter_key], flush=True)
    report = {"selected": {f"{part}_{people}": count for (part, people), count in totals.items()}, "scanned": dict(scanned)}
    (output/"selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-dual", type=int, default=128)
    parser.add_argument("--max-solo", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    select(args.root.resolve(), args.output.resolve(), args.max_dual, args.max_solo, args.workers)
