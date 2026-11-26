import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

from video_judgment import AREAS, observations, text_field


POSE_PROMPT = (
    "This is an RGBA image with transparency. Repose the one person in the input "
    "reference into a photorealistic neutral full-body character sheet. Preserve their "
    "visible face, age, skin tone, hair, build, and clothing details. Their face, eyes, "
    "shoulders, chest, hips, and feet point straight toward the camera. The person stands "
    "naturally upright with weight evenly distributed on both feet, legs straight but relaxed, "
    "feet flat, parallel, slightly apart and on the same line, with no foot ahead of the other. "
    "Both arms hang loosely straight down beside the body with both hands visible. "
    "The camera is level and centered, with no perspective tilt. Show their full silhouette "
    "from the top of the hair to the soles of both shoes, with clear empty space around it. "
    "Use even studio lighting. The transparent area contains only empty space, without background, "
    "furniture, floor, shadow, border, writing, watermark, props, or another person."
)

QC_SCHEMA = ("single_person", "upright", "front_facing", "stationary_feet", "head_to_toe", "visible_appearance_preserved")


def feet_geometry(image):
    alpha = np.asarray(image.convert("RGBA").getchannel("A"))
    foreground = alpha >= 128
    ys, xs = np.nonzero(foreground)
    if not len(ys) or foreground.mean() > .90:
        return False
    height = ys.max() - ys.min() + 1
    width = xs.max() - xs.min() + 1
    band = foreground[ys.max() - max(2, round(height * .026)):ys.max() + 1]
    occupied = np.flatnonzero(band.sum(axis=0) >= max(2, round(height * .004)))
    if len(occupied) < 4:
        return False
    gap = max(2, round(width * .045))
    runs = np.split(occupied, np.flatnonzero(np.diff(occupied) > gap) + 1)
    return sum(len(run) >= max(3, round(width * .055)) for run in runs) == 2


def contain_white(image, size, margin):
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    clear_fraction = float((alpha < 16).mean())
    usable_alpha = .08 <= clear_fraction <= .95
    if usable_alpha:
        bounds = Image.fromarray((alpha >= 32).astype(np.uint8) * 255).getbbox()
        rgba = rgba.crop(bounds)
    scale = min((size[0] - 2 * margin) / rgba.width, (size[1] - 2 * margin) / rgba.height)
    rgba = rgba.resize(
        (max(1, round(rgba.width * scale)), max(1, round(rgba.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGBA", size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba, ((size[0] - rgba.width) // 2, size[1] - margin - rgba.height))
    return canvas.convert("RGB"), usable_alpha


def load_image_pipeline(model):
    from diffusers import QwenImage21Pipeline

    pipe = QwenImage21Pipeline.from_pretrained(
        model, dtype=torch.bfloat16, local_files_only=True,
    )
    pipe.enable_model_cpu_offload()
    return pipe


def image_tool(args):
    pipe = load_image_pipeline(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    prior = {}
    if args.reuse_from:
        previous = json.loads((args.reuse_from / "generation.json").read_text())
        prior = {role["side"]: role for role in previous["roles"]}
    rerender = set(args.rerender_side or ("left", "right"))
    guide = None
    if args.pose_guide:
        with Image.open(args.pose_guide) as sample:
            alpha = sample.convert("RGBA").getchannel("A")
            background = Image.new("RGB", sample.size, "white")
            silhouette = Image.new("RGB", sample.size, "#444444")
            guide = Image.composite(silhouette, background, alpha)
    cards = []
    for index, (side, path) in enumerate((("left", args.left), ("right", args.right))):
        with Image.open(path) as input_image:
            reference = input_image.convert("RGB")
        seed = args.seed + index
        prompt = POSE_PROMPT
        if args.correction:
            prompt = f"{prompt} Correction for this attempt: {args.correction}"
        if guide is not None:
            prompt += (
                " Use input image 1 only for the person's appearance, face and exact outfit. "
                "Use input image 2, a gray silhouette, only for the body posture and placement of the two feet. "
                "Replace the pose in input image 1 completely with the symmetric stationary front pose of silhouette 2."
            )
        if side in prior and side not in rerender:
            if Path(prior[side]["input_reference"]).resolve() != path.resolve():
                raise ValueError(f"Cannot reuse {side}: its input reference changed")
            seed = prior[side]["seed"]
            with Image.open(args.reuse_from / f"{side}_rgba.png") as previous_image:
                raw = previous_image.copy()
        else:
            raw = pipe(
                image=[reference, guide] if guide is not None else reference, prompt=prompt,
                width=args.width, height=args.height,
                num_inference_steps=args.steps,
                generator=torch.Generator("cpu").manual_seed(seed),
                use_kv_cache=True,
            ).images[0]
        raw.save(args.output / f"{side}_rgba.png")
        white, matte_ok = contain_white(raw, (args.width, args.height), 38)
        white.save(args.output / f"{side}.png")
        tile, _ = contain_white(raw, (416, 480), 18)
        cards.append({
            "side": side, "input_reference": str(path.resolve()), "seed": seed,
            "matte_ok": matte_ok, "stationary_feet_geometry": feet_geometry(raw),
            "white_reference": f"{side}.png", "tile": tile,
        })
    stitched = Image.new("RGB", (832, 480), "white")
    for index, card in enumerate(cards):
        stitched.paste(card.pop("tile"), (416 * index, 0))
    stitched.save(args.output / "stitched.png")
    (args.output / "generation.json").write_text(json.dumps({
        "image_model": "Qwen/Qwen-Image-2.1", "prompt": POSE_PROMPT,
        "correction": args.correction, "steps": args.steps, "roles": cards,
        "status": "review_pending",
    }, indent=2) + "\n", encoding="utf-8")


def parse_object(text):
    match = re.search(r"\{[\s\S]*\}", text)
    try:
        return json.loads(match.group()) if match else {}
    except json.JSONDecodeError:
        return {}


def parse_checks(text):
    checks = parse_object(text)
    return {key: checks.get(key) if type(checks.get(key)) is bool else None for key in QC_SCHEMA}


class VisualReviewer:
    def __init__(self, model):
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model / "text_encoder", dtype=torch.bfloat16, local_files_only=True,
        ).eval().to("cuda")
        self.processor = Qwen3VLProcessor.from_pretrained(model / "processor", local_files_only=True)

    @torch.inference_mode()
    def read(self, images, prompt, *, max_new_tokens=240):
        messages = [{"role": "user", "content": [
            *({"type": "image", "image": image} for image in images),
            {"type": "text", "text": prompt},
        ]}]
        batch = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to("cuda")
        output = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.decode(output[0, batch["input_ids"].shape[1]:], skip_special_tokens=True)


def review_tool(args):
    reviewer = VisualReviewer(args.model)
    generation = json.loads((args.output / "generation.json").read_text(encoding="utf-8"))
    reports = []
    for role in generation["roles"]:
        with Image.open(role["input_reference"]) as image:
            reference = image.convert("RGB")
        with Image.open(args.output / role["white_reference"]) as image:
            generated = image.convert("RGB")
        reference.thumbnail((600, 600))
        generated.thumbnail((744, 744))
        prompt = (
            "Image 1 is an appearance reference. Image 2 is the generated single-character sheet. "
            "Judge Image 2 strictly. Upright means standing straight on both feet with arms down. "
            "Front-facing requires the face, the shoulders and the feet pointing toward camera. "
            "Check stationary_feet separately: both feet must be flat, parallel, uncrossed and side by side "
            "at the same depth. A lifted foot, crossed legs, or one foot clearly behind the other is false. "
            "Head-to-toe means the top of the hair and both entire shoes are inside the frame. "
            "Compare the visible hair, face, skin tone and clothing colors of the two images. "
            "Return only one JSON object with Boolean values for: " + ", ".join(QC_SCHEMA) + ". "
            "Use false if any check is visually uncertain."
        )
        raw = reviewer.read([reference, generated], prompt)
        checks = parse_checks(raw)
        if role.get("stationary_feet_geometry") is False:
            checks["stationary_feet"] = False
        reports.append({
            "side": role["side"], "matte_ok": role["matte_ok"],
            "stationary_feet_geometry": role.get("stationary_feet_geometry"), "checks": checks, "raw": raw,
        })
    accepted = all(result["matte_ok"] and all(result["checks"].values()) for result in reports)
    verdict = {"status": "accepted" if accepted else "needs_review", "roles": reports}
    (args.output / "review.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(verdict["status"], flush=True)


def scene_tool(args):
    mode = "RGBA" if args.layout == "preserve_cards" else "RGB"
    with Image.open(args.left) as image:
        left = image.convert(mode)
    with Image.open(args.right) as image:
        right = image.convert(mode)
    if args.layout == "preserve_cards":
        frame = Image.new("RGB", (args.width, args.height), "white")
        for center, card in zip((0.32, 0.68), (left, right)):
            alpha = card.getchannel("A")
            bounds = alpha.point(lambda value: 255 if value >= 32 else 0).getbbox()
            if not bounds or alpha.getextrema()[0] >= 16:
                raise ValueError("A white studio composition requires transparent approved character cutouts.")
            person = card.crop(bounds)
            scale = min(args.height * 0.87 / person.height, args.width * 0.31 / person.width)
            person = person.resize((round(person.width * scale), round(person.height * scale)), Image.Resampling.LANCZOS)
            frame.paste(person, (round(args.width * center - person.width / 2),
                                 round(args.height * 0.94 - person.height)), person)
        args.output.mkdir(parents=True, exist_ok=True)
        frame.save(args.output / "first_frame.png")
        return

    pipe = load_image_pipeline(args.model)
    prompt = (
        "Create one continuous photorealistic film frame with exactly two people in a shared physical scene. "
        "Image 1 is the character on screen-left. Image 2 is the character on screen-right. "
        "Preserve their distinct faces, clothing and hairstyles. Render exactly the opening instant requested, "
        "including each person's pose, gesture or contact, the shared setting and the camera composition. "
        "Use one coherent scene with physically plausible limbs and contact. Keep both people identifiable. "
        "Depict later actions only if the opening description places them in progress at frame one. "
        f"Opening-frame brief: {args.intent}"
    )
    if args.correction:
        prompt += f" Correct this layout issue: {args.correction}"
    frame = pipe(
        image=[left, right], prompt=prompt, width=args.width, height=args.height,
        num_inference_steps=args.steps, generator=torch.Generator("cpu").manual_seed(args.seed),
        use_kv_cache=True,
    ).images[0].convert("RGB")
    args.output.mkdir(parents=True, exist_ok=True)
    frame.resize((args.width, args.height), Image.Resampling.LANCZOS).save(args.output / "first_frame.png")


def gif_opening_tool(args):
    references = []
    for path in args.reference:
        with Image.open(path) as source:
            image = source.convert("RGBA")
            flattened = Image.new("RGB", image.size, "white")
            flattened.paste(image, mask=image.getchannel("A"))
            flattened.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            references.append(flattened)
    role_order = {
        2: "Image one is the screen-left character and image two is the screen-right character.",
        3: "Image one is the screen-left character, image two is the center character, and image three is the screen-right character.",
    }.get(len(references), "When the reference has multiple characters, preserve their screen order.")
    subject = "main objects" if args.object_scene else "character(s)"
    prompt = (
        f"Create a single continuous opening frame with exactly {args.people} {subject}. {role_order} "
        "Preserve the reference appearances, outfits and visual medium, including line art and cel colors in a drawing. "
        "Compose the requested scene for a fixed camera. Depict only the neutral opening instant, before any later "
        "movement. Keep faces and the body parts needed for the action clearly in frame. No panels, writing, "
        "new characters or duplicated limbs. "
        f"Opening pose and scene: {args.intent}"
    )
    if args.object_scene:
        prompt += " Keep the main subject an inanimate object in this opening, with no invented face or additional people."
    if args.correction:
        prompt += f" Fix this issue in the previous composition: {args.correction}"
    pipe = load_image_pipeline(args.model)
    image = pipe(
        image=references[0] if len(references) == 1 else references,
        prompt=prompt, width=args.width, height=args.height,
        num_inference_steps=args.steps, generator=torch.Generator("cpu").manual_seed(args.seed), use_kv_cache=True,
    ).images[0].convert("RGB")
    image.resize((args.width, args.height), Image.Resampling.LANCZOS).save(args.output)


def crop_region(image, bounds):
    x1, y1, x2, y2 = bounds
    dx, dy = (x2 - x1) * .22, (y2 - y1) * .20
    return image.crop((int(max(0, x1 - dx) * image.width), int(max(0, y1 - dy) * image.height),
                       round(min(1, x2 + dx) * image.width), round(min(1, y2 + dy) * image.height)))


def video_review_tool(args):
    import av

    sample = []
    focus = []
    focused_numbers = set(args.focus_frames or [])
    with av.open(str(args.video)) as video:
        stream = video.streams.video[0]
        duration = float(stream.duration * stream.time_base)
        fractions = iter((0, .25, .50, .75, .95))
        target = next(fractions)
        for number, frame in enumerate(video.decode(video=0)):
            selected = target is not None and frame.time is not None and frame.time >= target * duration
            if selected or number in focused_numbers:
                pixels = frame.to_image()
                if selected:
                    overview = pixels.copy()
                    overview.thumbnail((640, 480))
                    sample.append((number, overview))
                    target = next(fractions, None)
                if number in focused_numbers:
                    if args.focus_region:
                        pixels = crop_region(pixels, args.focus_region)
                    pixels.thumbnail((640, 480))
                    focus.append((number, pixels))
            if target is None and (not focused_numbers or number >= max(focused_numbers)):
                break
    if len(sample) < 3:
        raise RuntimeError("The draft has too few decodable review frames.")
    with Image.open(args.reference) as image:
        guide = image.convert("RGB")
    sample_frames = [number for number, _ in sample]
    focus_frames = [number for number, _ in focus]
    prompt = (
        "Extract frame-specific observations from a generated video. The first image shows reference characters A and B "
        f"on the left and right. The next images are full video frames numbered {sample_frames} in that order. "
        "Describe the opening arrangement, later appearance or identity changes, and visible action or motion. "
        "Include separate identity observations for two later frames. Compare both people with the guide, "
        "including distinguishable face and clothing details, and say which details are too small to confirm. "
        "Return one JSON object with observations (array of {frame, area, description}) and limitation (short string). "
        "Use area opening, identity or motion. Cite only provided frame numbers, with at most one observation per area "
        "per frame. Describe visible evidence and report uncertainty for details you cannot see. "
        f"Requested shot: {args.intent}"
    )
    if focus:
        mode = "fixed-region close-ups" if args.focus_region else "full-frame samples"
        prompt += (
            f" The final {len(focus)} images are supplemental {mode} at frames "
            f"{focus_frames}. Use them to describe brief actions; "
            "if a person leaves a crop, report uncertainty instead of treating it as absence."
        )
    raw = VisualReviewer(args.model).read([guide, *(image for _, image in sample + focus)], prompt,
                                          max_new_tokens=640)
    fields = parse_object(raw)
    result = {
        "sampled_frames": len(sample), "focus_frames": focus_frames,
        "observations": observations(fields, set(sample_frames + focus_frames), AREAS, "area"),
        "limitation": text_field(fields, "limitation"),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "video_observations.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen-Image-2.1 upright frontal character reference tool.")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    review = sub.add_parser("review")
    scene = sub.add_parser("scene")
    video_review = sub.add_parser("review-video")
    gif_opening = sub.add_parser("gif-opening")
    for command in (generate, review, scene, video_review, gif_opening):
        command.add_argument("--model", type=Path, required=True, help="Local official Qwen-Image-2.1 checkpoint.")
        command.add_argument("--output", type=Path, required=True)
    for command in (generate, scene):
        command.add_argument("--left", type=Path, required=True)
        command.add_argument("--right", type=Path, required=True)
        command.add_argument("--steps", type=int, default=40)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--correction")
    generate.add_argument("--width", type=int, default=768)
    generate.add_argument("--height", type=int, default=1152)
    generate.add_argument("--reuse-from", type=Path)
    generate.add_argument("--rerender-side", action="append", choices=("left", "right"))
    generate.add_argument("--pose-guide", type=Path, help="RGBA pose reference; only its gray silhouette is sent to the model.")
    scene.add_argument("--width", type=int, default=832)
    scene.add_argument("--height", type=int, default=480)
    scene.add_argument("--layout", choices=("generated", "preserve_cards"), default="generated")
    for command in (scene, video_review):
        command.add_argument("--intent", required=True)
    video_review.add_argument("--video", type=Path, required=True)
    video_review.add_argument("--reference", type=Path, required=True)
    video_review.add_argument("--focus-frames", nargs="+", type=int)
    video_review.add_argument("--focus-region", nargs=4, type=float)
    gif_opening.add_argument("--reference", action="append", type=Path, required=True)
    gif_opening.add_argument("--people", type=int, choices=(1, 2, 3), required=True)
    gif_opening.add_argument("--object-scene", action="store_true")
    gif_opening.add_argument("--intent", required=True)
    gif_opening.add_argument("--correction")
    gif_opening.add_argument("--seed", type=int, required=True)
    gif_opening.add_argument("--width", type=int, default=832)
    gif_opening.add_argument("--height", type=int, default=480)
    gif_opening.add_argument("--steps", type=int, default=28)
    args = parser.parse_args()
    tools = {"generate": image_tool, "review": review_tool, "scene": scene_tool,
             "review-video": video_review_tool, "gif-opening": gif_opening_tool}
    tools[args.command](args)
