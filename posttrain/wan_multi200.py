import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
import time
import xml.etree.ElementTree as ET

import cv2
from wan_face_data import FPS, SAMPLES, detect_faces, face_models, frames_at
from wan_face_eval import FaceEval
from wan_rl2000 import condition, publish


def read_rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def source(group):
    prefix, key = group.split(":", 1)
    return ("youtube" if prefix in {"kinetics", "celeb"} else prefix, key)


def shake_window(root, item):
    base = root / "data/character/two_person"
    frames = list(ET.parse(base/item["metadata"]).find("video/frames"))
    fps = item["fps"]
    offsets = [round(i*fps/FPS) for i in SAMPLES]
    starts = range(0, min(item["frames"],len(frames))-offsets[-1], 4)
    valid = [s for s in starts if all(int(frames[s+i].findtext("skeletons_amount","0")) == 2 for i in offsets)]
    if not valid:
        return
    target = valid[len(valid)//2]
    video = base/item["video"]
    cap = cv2.VideoCapture(str(video))
    try:
        images = frames_at(cap, target, SAMPLES)
    except (cv2.error,ValueError):
        return
    finally:
        cap.release()
    detector,_ = face_models(root)
    annotations = []
    for i,image in zip(SAMPLES,images):
        _, found = detect_faces(image,detector)
        boxes = [f[0] for f in found] if len(found)<=2 else []
        annotations.append({"frame":i,"boxes":boxes})
    actions = collections.Counter(s.findtext("action_name","") for i in offsets for s in
                                  frames[target+i].findall("skeletons/*"))
    desc = ", ".join(a.replace("_"," ") for a,n in actions.most_common() if a)
    return dict(group="shakefive:"+item["id"],video=str(video.relative_to(root)),split="train",people=2,
                anchor_s=target/fps,start_frame=target,face_samples=annotations,action=desc,
                prompt="Two people interacting. Observed actions include "+desc+".",
                two_person_annotation_samples=len(annotations))


def prepare(root, out):
    rng=random.Random(1124300)
    current=root/"outputs/face_pool_large_nov24/selected.jsonl"
    previous=read_rows(root/"outputs/face_sft_nov24/selected.jsonl")
    old={source(r["group"]) for r in previous}
    rows=read_rows(current)
    holdout={source(r["group"]) for r in rows if r["split"]=="val"}
    dual=[r for r in rows if r["split"]=="train" and r["people"]==2]
    # Keep newly mined Kinetics groups for the two-person RL reward.
    reserved={source(r["group"]) for r in dual if source(r["group"]) not in old}
    sft={}
    labeled=read_rows(root/"data/character/two_person/shakefive/video_manifest.jsonl")
    rng.shuffle(labeled)
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(lambda r:shake_window(root,r),labeled):
            if row:
                sft[source(row["group"])]=row
    for row in dual:
        key=source(row["group"])
        if len(sft)==200:
            break
        if key not in reserved and key not in holdout:
            sft[key]=row
    if len(sft)<200:
        # Only the remaining shortage is drawn from reserved groups.
        for row in dual:
            if len(sft)==200:
                break
            key=source(row["group"])
            if key not in holdout:
                sft[key]=row
    if len(sft)<200:
        # Use fresh Kinetics candidates with two verified faces; keep val sealed.
        from wan_face_data import candidates, inspect
        pools=candidates(root)
        candidates_=[r for tag in ("dual_candidate","dual_needs_review","dual_other") for r in pools.get(tag,[])]
        rng.shuffle(candidates_)
        with ThreadPoolExecutor(4) as pool:
            for offset in range(0,len(candidates_),12):
                batch=[r for r in candidates_[offset:offset+12] if source(r["group"]) not in sft|dict.fromkeys(holdout)]
                for row in pool.map(lambda r:inspect(root,r),batch):
                    if row and len(sft)<200:
                        sft[source(row["group"])]=row
                if len(sft)==200:
                    break
    assert len(sft)==200 and not (set(sft)&holdout)
    val=[r for r in rows if r["split"]=="val" and r["people"]==2]
    path=out/"sft.jsonl"
    tmp=path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r)+"\n" for r in [*sft.values(),*val]))
    tmp.replace(path)
    publish(out/"sft_split.json",dict(training=200,validation=len(val),previous_sft_overlap=len(set(sft)&old),
             datasets=dict(collections.Counter(r["group"].split(":")[0] for r in sft.values()))))


def bank(root,out):
    current=root/"outputs/face_pool_large_nov24/selected.jsonl"
    excludes={source(r["group"]) for p in (out/"sft.jsonl",root/"outputs/face_sft_nov24/selected.jsonl",
              root/"outputs/face_sft_nov23/data_v2/selected.jsonl") for r in read_rows(p)}
    rows=read_rows(current)
    excludes.update(source(r["group"]) for r in rows if r["split"]=="val")
    rows=[r for r in rows if r["split"]=="train" and source(r["group"]) not in excludes]
    rng=random.Random(300)
    rng.shuffle(rows)
    model=FaceEval(root)
    dest=out/"bank"
    dest.mkdir(exist_ok=True)
    records=[]
    for count in (2,1):
        for row in rows:
            key=source(row["group"])
            if row["people"]!=count or key in excludes:
                continue
            entry=condition(root,dest,row,model,len(records))
            if entry:
                records.append(entry)
                excludes.add(key)
            if len(records)>=(50 if count==2 else 150):
                break
    assert len(records)==150 and len({source(r["source_group"]) for r in records})==150
    publish(dest/"conditions.json",records)
    publish(out/"rl_split.json",dict(conditions=len(records),people=dict(collections.Counter(r["people"] for r in records)),
                                       sft_source_overlap=0))


def train(root,out,steps,learning_rate=5e-6,reward_model="local"):
    import wan_rl2000_engine as engine
    from wan_rl2000 import FaceReward
    sys.path.insert(0,str(root/"DiffSynth-Studio"))
    conf=json.loads((root/"posttrain/wan_i2v_posttrain.json").read_text())
    original=engine.CropReward
    if reward_model=="deepseek-flash-quality":
        from flash_quality_reward import FlashQualityReward
        flash_reward = FlashQualityReward(root)
        engine.CropReward = lambda path: flash_reward
    elif reward_model=="deepseek-flash":
        from flash_video_reward import FlashVideoReward
        flash_reward = FlashVideoReward(root)
        engine.CropReward = lambda path: flash_reward
    else:
        engine.CropReward=lambda path:FaceReward(FaceEval(root),original(path))
    bank_path=out/"bank/conditions.json"
    if (out/"use_pair_heavy").exists():
        while not (out/"pair_heavy_split.json").is_file():
            time.sleep(5)
        bank_path=out/"pair_heavy_bank/conditions.json"
        entries=json.loads(bank_path.read_text())
        assert sum(r["people"]==2 for r in entries)>=2*sum(r["people"]==1 for r in entries)
    selection=out/"rl_start.json"
    checkpoint=(Path(json.loads(selection.read_text())["checkpoint"])
                if selection.is_file() else out/"sft/step-0200.safetensors")
    settings=dict(conf["online_smoke"],sft_checkpoint=str(checkpoint),
                  learning_rate=learning_rate,condition_stream=str(bank_path),frames=49,
                  denoise_steps=12,samples_per_group=4,updates_per_group=1,resume_interval=1,
                  reward_model=reward_model,
                  pair_interleave=(out/"use_pair_heavy").exists())
    engine.tensor_smoke()
    engine.run(root,out/"rl",[],steps,settings)


if __name__=="__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "bank", "train"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("steps", type=int, nargs="?")
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--reward-model", choices=("local","deepseek-flash","deepseek-flash-quality"), default="local")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.out)
    elif args.mode == "bank":
        bank(args.root, args.out)
    else:
        if args.steps is None or args.steps < 1:
            parser.error("train requires a positive number of steps")
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("--learning-rate must be finite and positive")
        train(args.root, args.out, args.steps, args.learning_rate, args.reward_model)
