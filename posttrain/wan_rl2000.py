import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from wan_face_data import WIDTH, HEIGHT, SAMPLES, frames_at
from wan_face_eval import FaceEval


def publish(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def condition(root, dest, row, model, index):
    cap = cv2.VideoCapture(str(root / row["video"]))
    try:
        frames = frames_at(cap, row["start_frame"], SAMPLES, row.get("crop"))
    finally:
        cap.release()
    count = row["people"]
    ref_faces = model.features(frames[0])
    if len(ref_faces) != count:
        return
    ref = np.stack([f[1] for f in ref_faces])
    bank = [ref]
    for frame in frames[1:]:
        faces = model.features(frame)
        if len(faces) != count:
            continue
        vectors = np.stack([f[1] for f in faces])
        sim = ref @ vectors.T
        if min(sim.diagonal()) < .34:
            continue
        if count == 2 and min(sim.diagonal()-sim[::-1].diagonal()) < .10:
            continue
        bank.append(vectors)
    if len(bank) < 4:
        return
    path = dest / f"condition-{index:05d}.png"
    frames[0].save(path)
    np.save(path.with_suffix(".npy"), np.stack(bank))
    return dict(image=str(path), box=[0, 0, WIDTH, HEIGHT], prompt=row["prompt"],
                people=count, source_group=row["group"])


def build(root, out, source):
    dest = out / "bank"
    dest.mkdir(exist_ok=True, parents=True)
    index = dest / "conditions.json"
    records = json.loads(index.read_text()) if index.exists() else []
    seen = {r["source_group"] for r in records}
    model = FaceEval(root)
    while True:
        complete = (source.parent / "complete.json").exists()
        for line in source.read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                continue
            row = json.loads(line)
            if row["split"] != "train" or row["group"] in seen:
                continue
            seen.add(row["group"])
            entry = condition(root, dest, row, model, len(records))
            if entry:
                records.append(entry)
                publish(index, records)
        if complete:
            publish(dest / "complete.json", {"total":len(records)})
            return
        time.sleep(8)


class FaceReward:
    def __init__(self, model, appearance):
        self.model = model
        self.appearance = appearance

    def set_condition(self, row):
        self.bank = np.load(Path(row["image"]).with_suffix(".npy"))

    def __call__(self, image, frames, box):
        base = self.appearance(image, frames, box)
        count = self.bank.shape[1]
        scores = np.zeros((len(frames), count))
        hits = 0
        if base["crop_motion"] > 1e-6:
            for i, frame in enumerate(frames):
                faces = self.model.features(frame)
                if len(faces) != count:
                    continue
                hits += 1
                for role, face in enumerate(faces):
                    own = (self.bank[:, role] @ face[1]).max()
                    margin = 1.0
                    if count == 2:
                        other = (self.bank[:, 1-role] @ face[1]).max()
                        margin = np.clip((own-other)/.20, 0, 1)
                    scores[i, role] = np.clip((own-.18)/.68, 0, 1)*margin
        identity = .65*scores.mean(0).min() + .35*np.quantile(scores.min(1), .25)
        motion = min(1, base["crop_motion"]/.020)
        return {**base, "reward":float((.70*identity+.30*np.clip(.5+.5*base["appearance"],0,1))*motion),
                "face_score":float(identity), "face_coverage":hits/len(frames),
                **{f"face_{k}":float(v) for k,v in zip("AB",scores.mean(0))}}


if __name__ == "__main__":
    mode, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    cv2.setNumThreads(1)
    if mode == "prepare":
        build(root, out, root / "outputs/face_pool_large_nov24/selected.jsonl")
    elif mode == "train":
        sys.path.insert(0, str(root / "DiffSynth-Studio"))
        import wan_rl2000_engine as engine
        config = json.loads((root / "posttrain/wan_i2v_posttrain.json").read_text())
        original = engine.CropReward
        engine.CropReward = lambda path: FaceReward(FaceEval(root), original(path))
        init = root / "outputs/face_sft_nov24/fit/step-0120.safetensors"
        settings = dict(config["online_smoke"], sft_checkpoint=str(init), learning_rate=5e-6,
                        condition_stream=str(out/"bank/conditions.json"), frames=49,
                        denoise_steps=12, samples_per_group=4, updates_per_group=1)
        engine.tensor_smoke()
        engine.run(root, out/"fit", [], 2000, settings)
