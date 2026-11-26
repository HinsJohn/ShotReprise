import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np
from PIL import Image

from wan_face_data import HEIGHT, SAMPLES, WIDTH, train_frames
from wan_face_eval import FaceEval


def image_key(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def prepare(root, manifest, destination, count, seed):
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    rows = [row for row in rows if row["split"] == "train" and row["people"] == 2]
    random.Random(seed).shuffle(rows)
    rows.sort(key=lambda row: (row["visible_samples"], row["min_face_similarity"]), reverse=True)
    model = FaceEval(root)
    conditions = []
    samples = {}
    actions = set()
    destination.mkdir(parents=True, exist_ok=False)
    for row in rows:
        if row["action"] in actions:
            continue
        frames = train_frames(root/row["video"], row["start_frame"])
        faces = model.features(frames[0])
        if len(faces) != 2:
            continue
        reference = np.stack([record[1] for record in faces])
        pool = [[vector] for vector in reference]
        for index in SAMPLES[1:]:
            found = model.features(frames[index])
            if len(found) != 2:
                continue
            similarity = reference @ np.stack([record[1] for record in found]).T
            if min(similarity[0, 0], similarity[1, 1]) < .34:
                continue
            if min(similarity[0, 0]-similarity[1, 0], similarity[1, 1]-similarity[0, 1]) < .10:
                continue
            for role, record in enumerate(found):
                pool[role].append(record[1])
        if min(map(len, pool)) < 4:
            continue
        anchors = [np.stack(vectors) for vectors in pool]
        path = destination / f"condition-{len(conditions)+1:02d}.png"
        frames[0].save(path)
        actions.add(row["action"])
        condition = {"image": str(path), "box": [0, 0, WIDTH, HEIGHT], "prompt": row["prompt"],
                     "source_group": row["group"], "face_pool_sizes": [len(vectors) for vectors in pool]}
        conditions.append(condition)
        samples[image_key(frames[0])] = (anchors, [frames[index] for index in SAMPLES[1:]], frames[0])
        if len(conditions) == count:
            break
    if len(conditions) < count:
        raise ValueError(f"Need {count} independent two-person conditions, found {len(conditions)}.")
    (destination/"conditions.json").write_text(json.dumps(conditions, indent=2)+"\n")
    return conditions, samples, model


class IdentityReward:
    def __init__(self, model, pools, legacy):
        self.model = model
        self.pools = pools
        self.legacy = legacy

    def __call__(self, image, frames, box):
        prior = self.legacy(image, frames, box)
        if prior["crop_motion"] <= 1e-6:
            return {**prior, "reward": 0.0, "face_score": 0.0, "face_coverage": 0.0}
        anchors = self.pools[image_key(image)][0]
        role_scores = []
        visible = 0
        for frame in frames:
            faces = self.model.features(frame)
            if len(faces) != 2:
                role_scores.append([0.0, 0.0])
                continue
            visible += 1
            frame_scores = []
            for role, record in enumerate(faces):
                vector = record[1]
                own = float((anchors[role] @ vector).max())
                other = float((anchors[1-role] @ vector).max())
                identity = float(np.clip((own-.18)/.68, 0.0, 1.0))
                margin = float(np.clip((own-other)/.20, 0.0, 1.0))
                frame_scores.append(identity*margin)
            role_scores.append(frame_scores)
        scores = np.asarray(role_scores)
        face_score = .65 * scores.mean(axis=0).min() + .35 * np.quantile(scores.min(axis=1), .25)
        motion_factor = min(1.0, prior["crop_motion"]/.020)
        appearance = float(np.clip(.5+.5*prior["appearance"], 0.0, 1.0))
        reward = (.70*float(face_score)+.30*appearance)*motion_factor
        return {**prior, "reward": reward, "face_score": float(face_score),
                "face_coverage": visible/len(frames),
                "face_score_a":float(scores[:,0].mean()), "face_score_b":float(scores[:,1].mean())}


def run(args):
    cv2.setNumThreads(2)
    root = args.root.resolve()
    sys.path.insert(0, str(root/"DiffSynth-Studio"))
    import wan_i2v_sde_grpo_scale as old

    old.tensor_smoke()
    conditions, pools, model = prepare(root, args.manifest, args.condition_output, args.groups, args.seed)
    original_reward = old.CropReward
    config = json.loads((root/"posttrain/wan_i2v_posttrain.json").read_text())
    reward = IdentityReward(model, pools, original_reward(root/config["reward"]["appearance_model"]))
    calibration = []
    for condition, (_, real_samples, image) in zip(conditions, pools.values()):
        positive = reward(image, real_samples, tuple(condition["box"]))
        frozen = reward(image, [image, image], tuple(condition["box"]))
        swapped = reward(image, [frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for frame in real_samples],
                         tuple(condition["box"]))
        assert frozen["reward"] == 0.0 and positive["face_coverage"] >= .5 and positive["face_score"] > .25
        if positive["face_score"] - swapped["face_score"] < .10:
            raise RuntimeError("The face reward did not separate the intended A/B layout from a swapped control.")
        calibration.append({"condition":condition["image"],"real":positive,"frozen":frozen,"swapped":swapped})
    (args.condition_output/"reward_calibration.json").write_text(json.dumps(calibration,indent=2)+"\n")
    print("Calibrated face score on ground truth, static and swapped-role controls", flush=True)
    if args.calibrate_only:
        return

    old.CropReward = lambda directory: reward
    settings = {**config["online_smoke"], "initial_adapter":str(args.init.resolve()),
                "updates_per_group":1, "condition_stream":str((args.condition_output/"conditions.json").resolve()),
                "frames":49, "denoise_steps":12, "samples_per_group":4, "learning_rate":5e-6,
                "reward_components":{"face":0.70,"whole_frame_appearance":0.30,"motion_gate":0.020}}
    old.run(root, args.output, conditions, args.groups, settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for argument in ("root", "manifest", "output", "condition-output", "init"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--groups",type=int,default=4)
    parser.add_argument("--seed",type=int,default=110)
    parser.add_argument("--calibrate-only",action="store_true")
    run(parser.parse_args())
