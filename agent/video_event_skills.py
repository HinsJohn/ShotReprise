import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

import av
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from vision_inspection import ask, crop_region, decode_video, load_image, save_report
from video_judgment import observations, text_field


ROLES = ("A", "B")
COLORS = {"A": "#4ce0ff", "B": "#ffbb51"}
MAX_TRACK_SAMPLES = 96


def center(box):
    return np.array(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))


def crowded(boxes):
    a, b = boxes
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((box[2] - box[0]) * (box[3] - box[1]) for box in boxes)
    return overlap / smaller > 0.30 or abs(center(a)[0] - center(b)[0]) < 0.05


def clothing_signature(image, box):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    bands = []
    for top, bottom in ((0.23, 0.51), (0.52, 0.80)):
        bounds = (x1 + 0.25 * width, y1 + top * height, x2 - 0.25 * width, y1 + bottom * height)
        pixels = np.asarray(image.crop(tuple(round(value * size) for value, size in zip(bounds, image.size * 2))))
        bins = (pixels.astype(np.int32) // 64).reshape(-1, 3)
        histogram = np.bincount(bins @ np.array([16, 4, 1]), minlength=64)
        bands.append(histogram / histogram.sum())
    return np.concatenate(bands) / len(bands)


def assign_tracks(opening_image, opening_boxes, observations):
    if len(opening_boxes) != 2 or crowded(opening_boxes):
        raise ValueError("The approved first frame needs two distinct detector boxes to anchor A and B.")
    signatures = [clothing_signature(opening_image, box) for box in opening_boxes]
    previous = opening_boxes
    rows = []
    for meta, image, boxes in observations:
        roles = {}
        if len(boxes) == 2 and not crowded(boxes):
            appearance = [clothing_signature(image, box) for box in boxes]
            distances = np.array([[np.abs(a - b).sum() / 2 for b in appearance] for a in signatures])
            cost = distances.copy()
            if previous is not None:
                movement = np.array([[np.linalg.norm(center(a) - center(b)) for b in boxes] for a in previous])
                cost += 2.5 * movement
            direct = cost[0, 0] + cost[1, 1]
            flipped = cost[0, 1] + cost[1, 0]
            margin = 0.10 if previous is not None else 0.22
            if abs(direct - flipped) >= margin:
                order = (0, 1) if direct < flipped else (1, 0)
                good_appearance = max(distances[role, index] for role, index in enumerate(order)) <= 0.68
                appearance_margin = sum(distances[role, 1 - index] - distances[role, index]
                                        for role, index in enumerate(order))
                continuous = previous is not None and max(movement[role, index] for role, index in enumerate(order)) < 0.16
                if good_appearance and (appearance_margin >= margin or (continuous and appearance_margin >= -0.08)):
                    roles = {role: boxes[index] for role, index in zip(ROLES, order)}
        # After an ambiguous frame, require appearance evidence before assigning either role again.
        previous = list(roles.values()) or None
        rows.append({**meta, "roles": roles, "people_detected": len(boxes)})
    return rows


def track(args):
    from screen_kinetics_pairs import PersonDetector, SIDE, measure_frame

    info, _ = decode_video(args.video)
    last = info["last_frame"]
    if last < 0:
        raise ValueError("The video has no decodable frames.")
    if args.stride < 1:
        raise ValueError("Tracking stride must be positive.")
    stride = max(args.stride, (last + MAX_TRACK_SAMPLES - 2) // (MAX_TRACK_SAMPLES - 1))
    indexes = sorted({*range(0, last + 1, stride), last})
    _, frames = decode_video(args.video, indexes)
    opening = load_image(args.image, (960, 720))
    torch.set_num_threads(2)
    detector = PersonDetector(args.detector, "cuda" if torch.cuda.is_available() else "cpu")
    samples = [np.asarray(image.resize((SIDE, SIDE), Image.Resampling.BILINEAR))
               for image in [opening, *(image for _, image in frames)]]
    detections = []
    for offset in range(0, len(samples), 8):
        detections.extend(measure_frame(0, result)["boxes_ltr_normalized"]
                          for result in detector.predict(samples[offset:offset + 8]))
    rows = assign_tracks(opening, detections[0], ((meta, image, boxes)
                         for (meta, image), boxes in zip(frames, detections[1:])))
    return {"frames": rows, "stride": stride, "last_frame": last, "fps": info["fps"],
            "ambiguous_frames": [row["frame"] for row in rows if not row["roles"]]}


def event_image(image, box, frame, head_detail):
    full = image.copy()
    full.thumbnail((480, 360), Image.Resampling.LANCZOS)
    label = ImageDraw.Draw(full)
    label.rectangle((0, 0, 89, 17), fill="#202020")
    label.text((5, 3), f"Frame {frame}", fill="white")
    if not box:
        return full
    if head_detail:
        x1, y1, x2, y2 = box
        shoulder_inset = (x2 - x1) * 0.12
        box = (x1 + shoulder_inset, y1, x2 - shoulder_inset, y1 + (y2 - y1) * 0.32)
    detail = crop_region(image, box)
    if head_detail:
        detail = ImageOps.contain(detail, (180, full.height), Image.Resampling.LANCZOS)
    else:
        detail.thumbnail((160, full.height), Image.Resampling.LANCZOS)
    panel = Image.new("RGB", (full.width + detail.width + 4, full.height), "#202020")
    panel.paste(full, (0, 0))
    panel.paste(detail, (full.width + 4, (full.height - detail.height) // 2))
    return panel


def review_event(args):
    tracked = json.loads(args.tracks.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    event = next(event for event in plan["events"] if event["event_id"] == args.event)
    indexes = [row["frame"] for row in tracked["frames"] if args.start <= row["frame"] <= args.end]
    if len(indexes) < 2:
        raise ValueError("Choose a window with at least two tracked frames.")
    if len(indexes) > 8:
        indexes = [indexes[round(i * (len(indexes) - 1) / 7)] for i in range(8)]
    lookup = {row["frame"]: row["roles"] for row in tracked["frames"]}
    _, frames = decode_video(args.video, indexes)
    images = [load_image(path, (480, 480)) for path in (args.left, args.right)]
    metadata = []
    actor = event["actor"]
    nod_motion = bool(re.search(r"\bnod(?:s|ded|ding)?\b|点头", event["action"], re.IGNORECASE))
    head_detail = nod_motion and actor in ROLES
    for meta, image in frames:
        roles = lookup[meta["frame"]]
        images.append(event_image(image, roles.get(actor), meta["frame"], head_detail))
        metadata.append({**meta, "tracked_roles": list(roles), "has_detail": actor in roles})
    detail = "head and shoulders" if head_detail else "whole person"
    fields = ask(args.model, images, (
        "Extract visual evidence for one planned event from the provided two-person video panels. "
        "The first two images are reference cards for A and B. Each later panel has an exact decoded frame number. "
        f"The optional inset is the requested actor's {detail}; treat tracking as provisional. "
        "Describe directly visible actions or poses at each frame, and identify the visible actor by comparing to the references. "
        "For head movement describe chin, face and shoulder positions. Record visibility limits instead of inferring missing frames. "
        "Return only a JSON object with observations (array of {frame, actor, description}), "
        "using actor A, B or both only when visible identities are clear, and limitation (short string). "
        "One observation per frame and actor. Give observations without a pass/fail verdict. "
        f"Requested actor: {actor}. Requested action: {event['action']}. Frames: {json.dumps(metadata)}."
    ), max_new_tokens=640)
    return {
        "event_id": args.event, "actor": actor, "action": event["action"], "sampled_frames": metadata,
        "detail": "head_shoulders" if head_detail else "whole_person", "nod_motion": nod_motion,
        "observations": observations(fields, {row["frame"] for row in metadata}, (*ROLES, "both"), "actor"),
        "limitation": text_field(fields, "limitation"),
    }


def replay_boxes(rows):
    boxes = {row["frame"]: row["roles"] for row in rows}
    for start, end in zip(rows, rows[1:]):
        distance = end["frame"] - start["frame"]
        for step in range(1, distance):
            boxes[start["frame"] + step] = {
                role: [a + (b - a) * step / distance for a, b in zip(start["roles"][role], end["roles"][role])]
                for role in start["roles"].keys() & end["roles"].keys()
            }
    return boxes


def export_evidence(args):
    data = json.loads(args.tracks.read_text(encoding="utf-8"))
    roles_by_frame = replay_boxes(data["frames"])
    track_anchors = {row["frame"] for row in data["frames"]}
    reports = json.loads(args.report.read_text(encoding="utf-8"))
    evidence = reports["evidence_frames"]
    sampled = [item["frame"] for item in reports["sampled_frames"]]
    context = reports.get("context_frames", [])
    bounds = (evidence or sampled) + context
    start = max(0, min(bounds) - 4)
    end = min(data["last_frame"], max(bounds) + 4)
    _, frames = decode_video(args.video, range(start, end + 1))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "evidence.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=Fraction(data["fps"] or 24).limit_denominator(1001))
        stream.options = {"preset": "veryfast", "crf": "20"}
        stream.width, stream.height = (size // 2 * 2 for size in frames[0][1].size)
        stream.pix_fmt = "yuv420p"
        for meta, image in frames:
            frame = meta["frame"]
            image = image.crop((0, 0, stream.width, stream.height))
            brush = ImageDraw.Draw(image)
            visible_roles = roles_by_frame.get(frame, {})
            for role, box in visible_roles.items():
                x1, y1, x2, y2 = (round(value * size) for value, size in zip(box, image.size * 2))
                brush.rectangle((x1, y1, x2, y2), outline=COLORS[role], width=3)
                tag = role if frame in track_anchors else f"{role}~"
                brush.text((x1 + 4, y1 + 4), tag, fill=COLORS[role], stroke_width=2, stroke_fill="black")
            verdict = reports.get("effective_verdict", reports["verdict"])
            stamp = f"{reports['event_id']} {reports['actor']} | {verdict} | frame {frame} | {meta['time_ms']} ms"
            if frame in evidence:
                stamp += " | cited"
            elif frame in context:
                stamp += " | earlier-event evidence"
            if not visible_roles:
                stamp += " | identity uncertain"
            brush.rectangle((0, 0, image.width, 22), fill="black")
            brush.text((6, 4), stamp, fill="white")
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return {"clip": str(path), "start_frame": start, "end_frame": end}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("track", "review-event", "export-evidence"))
    parser.add_argument("--output", type=Path, required=True)
    for field in ("model", "video", "image", "detector", "left", "right", "tracks", "plan", "report"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--event")
    args = parser.parse_args()
    commands = {"track": track, "review-event": review_event, "export-evidence": export_evidence}
    save_report(args.output, commands[args.command](args))
