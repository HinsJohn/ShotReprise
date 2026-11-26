"""Run a resumable collection of GIF briefs through the existing GIF Agent."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from PIL import Image, ImageChops, ImageSequence, ImageStat


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish_json(path, value):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def inspect_gif(path):
    with Image.open(path) as gif:
        if gif.format != "GIF" or gif.n_frames < 2 or gif.info.get("loop") != 0:
            raise ValueError("Expected a looping multi-frame GIF")
        frames = gif.n_frames
        size = gif.size
        reference = gif.convert("RGB").resize((160, 96))
        duration, change = 0, 0.0
        for index, frame in enumerate(ImageSequence.Iterator(gif)):
            duration += frame.info["duration"]
            if index % 2 == 0:
                small = frame.convert("RGB").resize(reference.size)
                delta = ImageChops.difference(reference, small)
                change = max(change, sum(ImageStat.Stat(delta).mean) / (3 * 255))
    return {"frames": frames, "duration_ms": duration, "width": size[0], "height": size[1],
            "peak_frame_difference": round(change, 5)}


def candidate_from(attempt):
    trace_path = attempt / "trace.json"
    if not trace_path.is_file():
        return None
    trace = read_json(trace_path)
    drafts = []
    for name, draft in trace["drafts"].items():
        path = attempt / f"{name}.gif"
        if "frames" not in draft or not path.is_file():
            continue
        try:
            metadata = inspect_gif(path)
        except (OSError, ValueError):
            continue
        reviews = draft.get("review") or {}
        checks = reviews.get("checks", {})
        priority = tuple({"pass": 2, "uncertain": 1, "fail": 0}.get(checks.get(k), 0)
                         for k in ("identity", "visual_quality", "action", "loop"))
        selected = trace.get("selected") == name
        moves = metadata["peak_frame_difference"] >= .0015
        candidate = {"media": path, "metadata": metadata, "review": reviews,
                     "opening": Path(draft.get("first_frame", attempt / "first_frame.png")),
                     "draft_id": name, "revisions": trace.get("revisions", []),
                     "status": "accepted" if selected and trace["status"] == "accepted" else "needs_review",
                     "selection_source": "deepseek" if selected else "fallback"}
        if selected:
            return candidate
        drafts.append(((*priority[:2], moves, *priority[2:]), candidate))
    return max(drafts, default=(None, None), key=lambda item: item[0])[1]


def run_attempt(args, case, attempt, number, fallback=False):
    refs = case["references"]
    motion = case["motion"]
    baseline = case.get("baseline")
    command = [
        sys.executable, str(args.agent / "direct_two_character_video.py"), "gif",
        "--output", str(attempt), "--checkpoint", str(args.checkpoint),
        "--wan-script", str(args.wan_script),
        "--diffsynth", str(args.base / "DiffSynth-Studio"), "--people", str(case.get("people", 1)),
        "--seed", str(baseline["seed"] if baseline else case["seed"] + number - 1),
        "--resolution", args.resolution, "--image-steps", str(args.image_steps),
        "--wan-steps", str(baseline["wan_steps"] if baseline else args.wan_steps),
        "--max-openings", "1" if baseline else "2", "--max-renders", "2",
        "--gpu-lock", str(args.output / "gpu.lock"),
        "--initial-profile", case.get("profile", "short"), "--intent", motion, "--initial-motion-prompt", motion,
    ]
    if fallback:
        command.extend(("--first-frame", refs[0]))
    else:
        command.extend(("--image-model", str(args.base / "models/Qwen-Image-2.1"),
                        "--image-deps", str(args.image_deps), "--opening", case["opening"]))
        for ref in refs:
            command.extend(("--reference", ref))
    if case.get("object_scene"):
        command.append("--object-scene")
    if case.get("beat"):
        command.extend(("--beat", case["beat"]))
    if baseline:
        source = attempt.with_suffix(".baseline.json")
        publish_json(source, baseline)
        command.extend(("--resume-draft", str(source)))
    with attempt.with_suffix(".log").open("w", encoding="utf-8") as log:
        try:
            return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=1500).returncode
        except subprocess.TimeoutExpired:
            return 124


def copy_atomic(source, target):
    pending = target.with_suffix(target.suffix + ".part")
    shutil.copyfile(source, pending)
    pending.replace(target)


def run_case(args, spec, directory):
    directory.mkdir(exist_ok=True)
    baseline = spec.get("baseline")
    for number in range(1, 4):
        attempt = directory / f"attempt-{number}"
        if not attempt.exists():
            code = run_attempt(args, spec, attempt, number,
                               fallback=not baseline and number == 3 and len(spec["references"]) == 1)
            print(f"{spec['id']} attempt {number} exit {code}", flush=True)
        candidate = candidate_from(attempt)
        if candidate and (not baseline or candidate["selection_source"] == "deepseek"):
            break
    else:
        reason = "DeepSeek did not select a reviewed draft." if baseline else "No playable GIF was produced."
        publish_json(directory / "failure.json", {"case": spec, "reason": reason})
        return False

    media = candidate["media"]
    target = args.output / "finished" / f"{spec['id']}.gif"
    copy_atomic(media, target)
    for preview, suffix in ((media.with_suffix(".jpg"), ".jpg"), (candidate["opening"], "-opening.png")):
        if preview.is_file():
            copy_atomic(preview, args.output / "previews" / f"{spec['id']}{suffix}")
    report = {
        "case": {key: value for key, value in spec.items() if key != "baseline"},
        "gif": target.name, "metadata": candidate["metadata"], "review": candidate["review"],
        "status": candidate["status"], "attempt": attempt.name, "selected_draft": candidate["draft_id"],
        "selection_source": candidate["selection_source"], "revisions": candidate["revisions"],
        "opening_mode": "input_reference" if attempt.name == "attempt-3" and len(spec["references"]) == 1
        else "qwen_image_21",
    }
    if baseline:
        trace = read_json(attempt / "trace.json")
        report["comparison"] = {"reason": trace["reason"], "baseline_sha256": baseline["gif_sha256"],
                                "versions": {name: draft["review"] for name, draft in trace["drafts"].items()
                                             if "review" in draft}}
    publish_json(directory / "result.json", report)
    return True


def process_case(args, case, directory):
    print(time.strftime("%H:%M:%S"), "start", case["id"], flush=True)
    done = run_case(args, case, directory)
    print(time.strftime("%H:%M:%S"), "done", case["id"], done, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "agent", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--wan-script", type=Path)
    parser.add_argument("--image-deps", type=Path)
    parser.add_argument("--total", type=int, default=40)
    parser.add_argument("--resolution", default="640x384")
    parser.add_argument("--image-steps", type=int, default=22)
    parser.add_argument("--wan-steps", type=int, default=18)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    for name in ("base", "agent", "checkpoint", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.wan_script = (args.wan_script or args.base / "inference" / "infer_24fps.py").resolve()
    args.image_deps = (args.image_deps or args.base / ".deps" / "qwen21").resolve()
    os.environ.setdefault("WAN_MODEL_DIR", str(args.base / "models" / "Wan2.2-TI2V-5B"))
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("Set the DeepSeek credential in the environment.")
    for folder in ("queue", "cases", "finished", "previews"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    running = args.output / "cases"
    active = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            for path in sorted((args.output / "queue").glob("*.json")):
                if len(active) >= args.workers:
                    break
                case = read_json(path)
                identifier = case["id"]
                directory = running / identifier
                if identifier in active or (directory / "result.json").exists() or (directory / "failure.json").exists():
                    continue
                active[identifier] = pool.submit(process_case, args, case, directory)
            if active:
                done, _ = wait(active.values(), timeout=3, return_when=FIRST_COMPLETED)
                for identifier, job in list(active.items()):
                    if job in done:
                        job.result()
                        del active[identifier]
                continue
            completed = len(list(running.glob("*/result.json")))
            failed = len(list(running.glob("*/failure.json")))
            if completed + failed >= args.total:
                print("Finished", completed, "GIFs", failed, "failed cases", flush=True)
                return int(bool(failed))
            time.sleep(3)


if __name__ == "__main__":
    raise SystemExit(main())
