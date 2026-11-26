import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageSequence


def read_gif(path):
    with Image.open(path) as gif:
        if gif.info.get("loop") != 0:
            raise ValueError(f"{path} is not an infinite loop.")
        size = gif.size
        frames = [(frame.convert("RGB"), frame.info["duration"]) for frame in ImageSequence.Iterator(gif)]
    return size, frames


def build(case):
    trace = json.loads((case / "trace.json").read_text(encoding="utf-8"))
    if "comparison" not in trace:
        print(f"{case.name}: no paired render, opening status={trace.get('opening', {}).get('status')}")
        return
    locked = trace["comparison"]
    first_frame = case / "first_frame.png"
    if hashlib.sha256(first_frame.read_bytes()).hexdigest() != locked["first_frame_sha256"]:
        raise ValueError("The published first frame differs from the locked input.")
    expected = {"image": str(first_frame.resolve()), "prompt": locked["motion_prompt"], "seed": locked["seed"],
                **{key: locked[key] for key in ("width", "height", "frames", "steps")}}
    labels = []
    sources = []
    for variant in ("a", "b"):
        draft = trace["drafts"][variant]
        if "review" not in draft:
            raise ValueError(f"Variant {variant} is missing a review.")
        settings = json.loads((case / f"{variant}.json").read_text(encoding="utf-8"))["args"]
        if any(settings[key] != value for key, value in expected.items()) or settings["lora"] != draft["checkpoint"]:
            raise ValueError(f"Variant {variant} differs from the locked inference inputs.")
        labels.append(f"RL {int(Path(draft['checkpoint']).stem.removeprefix('update-'))}")
        sources.append(read_gif(case / f"{variant}.gif"))

    (width, height), left = sources[0]
    other_size, right = sources[1]
    timing = [duration for _, duration in left]
    if other_size != (width, height) or [duration for _, duration in right] != timing:
        raise ValueError("The two GIFs have different dimensions or timing.")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    header = 32
    frames = []
    for (a, _), (b, _) in zip(left, right, strict=True):
        panel = Image.new("RGB", (width * 2, height + header), "#191919")
        draw = ImageDraw.Draw(panel)
        for column, (frame, label) in enumerate(zip((a, b), labels, strict=True)):
            x = column * width
            draw.text((x + width // 2, header // 2), label, font=font, fill="white", anchor="mm")
            panel.paste(frame, (x, header))
        frames.append(panel.quantize(colors=256))

    target = case / "comparison.gif"
    temporary = target.with_suffix(".part.gif")
    try:
        frames[0].save(temporary, save_all=True, append_images=frames[1:], duration=timing, loop=0, disposal=2)
        with Image.open(temporary) as result:
            total_ms = sum(frame.info["duration"] for frame in ImageSequence.Iterator(result))
            if result.size != (width * 2, height + header) or total_ms != sum(timing):
                raise ValueError("The comparison GIF did not preserve the two variants' timing.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{case.name}: {labels}, {len(timing)} source frames, {sum(timing)} ms, {target.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify and align the two GIFs from a locked checkpoint comparison.")
    parser.add_argument("cases", nargs="+", type=Path)
    for case in parser.parse_args().cases:
        build(case)
