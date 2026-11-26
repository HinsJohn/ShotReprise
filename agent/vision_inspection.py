import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
import torch

from qwen21_character_references import VisualReviewer, crop_region, parse_object


def load_image(path, size=(720, 720)):
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    return image


def save_report(output, report):
    output.mkdir(parents=True, exist_ok=True)
    (output / "observation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ask(model, images, prompt, *, max_new_tokens=240):
    if not torch.cuda.is_available():
        raise RuntimeError("The local Qwen3-VL assessor requires CUDA on this instance.")
    raw = VisualReviewer(model).read(images, prompt, max_new_tokens=max_new_tokens)
    fields = parse_object(raw)
    return fields if isinstance(fields, dict) else {}


def short_field(report, name):
    value = report.get(name)
    return value[:650] if isinstance(value, str) else ""


def bool_field(report, name):
    value = report.get(name)
    return value if type(value) is bool else None


def assessment(args):
    items = []
    reviewer = None
    if not torch.cuda.is_available():
        raise RuntimeError("The local Qwen3-VL assessor requires CUDA on this instance.")
    for side in ("left", "right"):
        image = load_image(getattr(args, side))
        if reviewer is None:
            reviewer = VisualReviewer(args.model)
        role = "A" if side == "left" else "B"
        fields = parse_object(reviewer.read([image], (
            f"This image is the individual appearance reference supplied for character {role}. Evaluate only this "
            "one image and the appearance of that character. One identifiable main person is the expected input and "
            "makes the target unambiguous. No second person, staging, special action or studio background is needed. "
            "The output will be an upright frontal head-to-toe character sheet on white; the source can have another "
            "pose or background. Assess which appearance details are visible in this source. Use ready when the "
            "target is identifiable and the face and entire outfit are visible. Use limited for an identifiable "
            "person with some details obscured or out of frame. Use replace_reference if there is no identifiable "
            "person or multiple equally plausible people. Missing details must concern this person's appearance. "
            "Return one JSON object: status (ready, limited, replace_reference), target_unambiguous (Boolean), "
            "face_visible (Boolean), full_outfit_visible (Boolean), visible_evidence, missing_details, generation_hint "
            "(short strings)."
        )))
        status = fields.get("status")
        unambiguous = bool_field(fields, "target_unambiguous")
        face = bool_field(fields, "face_visible")
        outfit = bool_field(fields, "full_outfit_visible")
        if unambiguous is False:
            status = "replace_reference"
        elif unambiguous is True and status in ("ready", "replace_reference"):
            status = "ready" if face is True and outfit is True else "limited"
        elif status == "ready":
            status = "limited"
        if status not in ("ready", "limited", "replace_reference"):
            status = "uncertain"
        items.append({
            "side": side, "status": status, "target_unambiguous": unambiguous,
            "face_visible": face, "full_outfit_visible": outfit,
            **{key: short_field(fields, key) for key in ("visible_evidence", "missing_details", "generation_hint")},
        })
    priority = ("ready", "limited", "uncertain", "replace_reference")
    return {"status": max((item["status"] for item in items), key=priority.index), "roles": items}


def first_frame(args):
    images = [load_image(path) for path in (args.left, args.right, args.image)]
    fields = ask(args.model, images, (
        "Image 1 is character A (initially screen-left), image 2 is character B (initially screen-right), "
        "image 3 is a candidate video first frame. Assess only the instant shown. "
        "Check two distinct people, correct appearance-to-position binding, visibility and framing for the requested actions. "
        "Check that each required opening pose, gesture and contact matches the proposed opening and "
        "that the setting and framing match the requested shot. Later actions belong in the video. "
        "Check for duplicated limbs, fused characters, or implausible contact. "
        "Return one JSON object with decision (ready, revise, uncertain), exactly_two_people, placement_matches, "
        "faces_and_limbs_usable, opening_pose_matches, scene_matches (each Boolean or null), "
        "evidence, correction (short strings). Mention which role, scene element or contact needs a correction. "
        f"User shot: {args.intent}. Proposed opening: {args.question}"
    ))
    checks = {key: bool_field(fields, key) for key in ("exactly_two_people", "placement_matches",
              "faces_and_limbs_usable", "opening_pose_matches", "scene_matches")}
    decision = fields.get("decision")
    if decision not in ("ready", "revise", "uncertain"):
        decision = "uncertain"
    if any(value is False for value in checks.values()):
        decision = "revise"
    elif decision == "ready" and not all(checks.values()):
        decision = "uncertain"
    return {"decision": decision, **checks, "evidence": short_field(fields, "evidence"), "correction": short_field(fields, "correction")}


def decode_video(path, indices=()):
    requested = set(indices)
    frames = []
    count = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else None
        origin = None
        last = None
        for index, frame in enumerate(container.decode(video=0)):
            if origin is None and frame.time is not None:
                origin = frame.time
            position = frame.time - origin if frame.time is not None else (index / fps if fps else None)
            count = index + 1
            last = position
            if index in requested:
                time_ms = round(position * 1000) if position is not None else None
                frames.append(({"frame": index, "time_ms": time_ms}, frame.to_image()))
            if requested and index >= max(requested):
                break
        if requested - {item["frame"] for item, _ in frames}:
            raise ValueError(f"Frame index is out of range. Last decoded frame is {count - 1}.")
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else None
        info = {
            "frame_count": count, "first_frame": 0, "last_frame": count - 1,
            "duration_ms": round(duration * 1000) if duration is not None else None,
            "last_frame_time_ms": round(last * 1000) if last is not None else None,
            "fps": fps, "width": stream.width, "height": stream.height,
        }
    return info, frames


def frame_indices(start, end, stride, maximum):
    if start < 0 or end < start or stride < 1 or (end - start) // stride + 1 > maximum:
        raise ValueError(f"Use valid zero-based frame bounds and request at most {maximum} frames per call.")
    return range(start, end + 1, stride)


def locate_people(args):
    from screen_kinetics_pairs import PersonDetector, SIDE, measure_frame

    if args.video:
        _, frames = decode_video(args.video, frame_indices(args.start_frame, args.end_frame, args.stride, 12))
    else:
        frames = [({"frame": 0, "time_ms": None}, load_image(args.image))]
    torch.set_num_threads(2)
    detector = PersonDetector(args.detector, "cuda" if torch.cuda.is_available() else "cpu")
    samples = [np.asarray(image.resize((SIDE, SIDE), Image.Resampling.BILINEAR)) for _, image in frames]
    results = []
    for (meta, image), detections in zip(frames, detector.predict(samples)):
        sample = measure_frame((meta["time_ms"] or 0) / 1000, detections)
        people = [{"person_index": index, "box_xyxy_normalized": box, "score": score}
                  for index, (box, score) in enumerate(zip(sample["boxes_ltr_normalized"], sample["scores_ltr"]))]
        results.append({**meta, "width": image.width, "height": image.height, "people": people})
    return {"frames": results, "index_meaning": "Left-to-right screen order within each frame; indexes are not character IDs."}


def inspect_window(args):
    _, frames = decode_video(args.video, frame_indices(args.start_frame, args.end_frame, args.stride, 8))
    images = [load_image(args.left, (520, 520)), load_image(args.right, (520, 520))]
    for _, image in frames:
        if args.region:
            image = crop_region(image, args.region)
        image.thumbnail((640, 480), Image.Resampling.LANCZOS)
        images.append(image)
    indexes = [meta for meta, _ in frames]
    fields = ask(args.model, images, (
        "Images 1 and 2 are the reference cards for character A and character B, initially left and right. "
        "Remaining images are an ordered excerpt from a single draft, with exact decoded frame numbers below. "
        "Resolve the requested question using visible motion and appearance. With a cropped excerpt, the window "
        "is fixed in screen coordinates and the subject can move out of it. Do not infer invisibly missing motion "
        "or assume a character ID from screen position. Return one JSON object with result (observed, "
        "contradicted, uncertain), character (A, B, unknown, both), evidence_frames (list of decoded frame "
        "numbers from the excerpt), evidence (short string), and limitation (short string). "
        f"Frame metadata: {json.dumps(indexes)}. User intent: {args.intent}. Question: {args.question}."
    ))
    valid = {item["frame"] for item in indexes}
    quoted = fields.get("evidence_frames")
    evidence_frames = sorted({number for number in quoted if type(number) is int and number in valid}) if isinstance(quoted, list) else []
    result = fields.get("result")
    character = fields.get("character")
    return {
        "result": result if result in ("observed", "contradicted", "uncertain") and evidence_frames else "uncertain",
        "character": character if character in ("A", "B", "unknown", "both") else "unknown",
        "sampled_frames": indexes, "evidence_frames": evidence_frames, "cropped": args.region is not None,
        "evidence": short_field(fields, "evidence"), "limitation": short_field(fields, "limitation"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("assess", "first-frame", "probe", "locate", "inspect-window"))
    parser.add_argument("--output", required=True, type=Path)
    for field in ("model", "left", "right", "image", "video", "detector"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--intent", default="")
    parser.add_argument("--question", default="")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--region", nargs=4, type=float)
    args = parser.parse_args()
    commands = {"assess": assessment, "first-frame": first_frame, "probe": lambda args: decode_video(args.video)[0],
                "locate": locate_people, "inspect-window": inspect_window}
    save_report(args.output, commands[args.command](args))
