"""Start the ReAct GIF director using a named inference preset."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "inference.json")
    parser.add_argument("--preset", default="batch")
    parser.add_argument("--print-command", action="store_true")
    parser.epilog = ("Remaining flags are passed to the GIF director. "
                     "Run python agent/direct_two_character_video.py gif --help for its options.")
    args, forwarded = parser.parse_known_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if args.preset not in settings["presets"]:
        parser.error(f"unknown preset: {args.preset}")
    paths = {name: (ROOT / Path(value).expanduser()).resolve() for name, value in settings["paths"].items()}
    env = dict(os.environ)
    env.setdefault("WAN_MODEL_DIR", str(paths["wan_model"]))
    command = [
        sys.executable, str(ROOT / "agent" / "direct_two_character_video.py"), "gif",
        "--checkpoint", str(paths["checkpoint"]), "--wan-script", str(ROOT / "inference" / "infer_24fps.py"),
        "--diffsynth", str(paths["diffsynth"]), "--image-model", str(paths["qwen_model"]),
        "--image-deps", str(paths["qwen_deps"]),
    ]
    for key, value in settings["presets"][args.preset].items():
        command.extend(("--" + key.replace("_", "-"), str(value)))
    command.extend(forwarded)
    if args.print_command:
        print(json.dumps({"WAN_MODEL_DIR": env["WAN_MODEL_DIR"], "argv": command}, ensure_ascii=False, indent=2))
        return 0
    return subprocess.run(command, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
