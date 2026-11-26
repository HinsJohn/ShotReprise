import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from deepseek_react import DeepSeekFlash, MODEL, run_loop
from video_judgment import judge_event, judge_video


def tool(name, description, required=(), **properties):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(required), "additionalProperties": False},
    }}


def validate_argument(name, value, schema):
    kind = schema["type"]
    if kind == "object":
        properties = schema["properties"]
        if not isinstance(value, dict) or set(value) - properties.keys() or not set(schema["required"]) <= value.keys():
            raise ValueError(f"{name} does not match the declared fields.")
        for key, item in value.items():
            validate_argument(f"{name}.{key}", item, properties[key])
    elif kind == "array":
        if not isinstance(value, list) or not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise ValueError(f"{name} must contain between {schema['minItems']} and {schema['maxItems']} items.")
        for index, item in enumerate(value):
            validate_argument(f"{name}[{index}]", item, schema["items"])
    elif kind == "string" and (not isinstance(value, str) or len(value) > 4000 or "\0" in value):
        raise ValueError(f"{name} must be a string of at most 4000 characters.")
    elif kind == "integer" and (type(value) is not int or not 0 <= value < 2**32):
        raise ValueError(f"{name} must be a nonnegative 32-bit integer.")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{name} must be one of the declared values.")


TEXT = {"type": "string"}
SEED = {"type": "integer"}
SIDE = {"type": "string", "enum": ["left", "right"]}
RETRY_SETTINGS = ("motion_prompt", "seed", "first_frame")
RESOLUTIONS = {"832x480": (832, 480), "1216x704": (1216, 704)}
EVENTS = {"type": "array", "minItems": 1, "maxItems": 6, "items": {
    "type": "object", "required": ["actor", "action"], "additionalProperties": False,
    "properties": {"actor": {"type": "string", "enum": ["A", "B", "both"]}, "action": TEXT, "after": SEED},
}}
TOOLS = [
    tool("plan_shot", "Lock an acceptance plan from the user's brief before rendering. Give 1 to 6 visually "
         "verifiable events. Actor A starts left, B starts right. To require an event after another, set after "
         "to the earlier event's 1-based number. The plan stays fixed across video versions.",
         ("events",), events=EVENTS),
    tool("assess_character_inputs", "Before generating white-background images, have Qwen3-VL inspect the two source inputs. "
         "Returns visible appearance evidence, missing details, and ready, limited, uncertain, or replace_reference for each role."),
    tool("generate_character_references",
         "Generate frontal, upright white-background character images. Use reuse_from and rerender_sides together to keep approved sides. "
         "A pose_guide_side uses only the silhouette of a side that passed pose checks in the reused artifact.",
         correction=TEXT, reuse_from=TEXT, rerender_sides={"type": "array", "items": SIDE, "minItems": 1, "maxItems": 2},
         pose_guide_side=SIDE, seed=SEED),
    tool("review_character_references", "Inspect both character images using the VLM and foot geometry.",
         ("characters_id",), characters_id=TEXT),
    tool("generate_first_frame", "Stage a scene from accepted characters. Use preserve_cards only for a plain "
         "white studio with neutral front-facing poses, to retain the character faces without redrawing both people. "
         "For other scenes use generated and describe the setting, camera, left/right roles and exactly what each person is doing at frame one.",
         ("characters_id", "scene_prompt"), characters_id=TEXT, scene_prompt=TEXT, correction=TEXT, seed=SEED,
         layout={"type": "string", "enum": ["generated", "preserve_cards"]}),
    tool("inspect_first_frame", "Check a generated first frame against the two approved references before spending video compute.",
         ("first_frame_id",), first_frame_id=TEXT),
    tool("render_video", "Use Wan with an approved first frame. An initial draft needs motion_prompt. For a retry "
         "provide retry_of and select the single setting to change: motion_prompt (fixed image and seed), "
         "seed (fixed image and prompt; omit seed to use the next unused one), or first_frame "
         "(supply a different approved first_frame_id; fixed prompt and seed). Omitted unchanged inputs are inherited.",
         ("first_frame_id",), first_frame_id=TEXT, motion_prompt=TEXT, seed=SEED, retry_of=TEXT,
         retry_mode={"type": "string", "enum": list(RETRY_SETTINGS)}, decision_reason=TEXT),
    tool("review_video", "Compare the video frames and character references against the original request. "
         "Pass a same-video observation_id from inspect_video_window or review_video_event to include those frames in a fresh review.",
         ("video_id",), video_id=TEXT, observation_id=TEXT),
    tool("probe_video", "Read the exact decoded frame count, valid zero-based indexes, frame rate and timing.",
         ("video_id",), video_id=TEXT),
    tool("locate_people", "Locate people in a first-frame image or sampled video frames. Returns normalized boxes and anchor IDs, not identity tracks. "
         "start_frame and end_frame are inclusive, zero-based. Maximum 12 sampled frames.",
         ("artifact_id",), artifact_id=TEXT, start_frame=SEED, end_frame=SEED, stride=SEED),
    tool("inspect_video_window", "Ask Qwen3-VL a specific question about exact frames, for example whether B nods. "
         "Use a same-video anchor_id from locate_people to zoom into a fixed region. Maximum 8 sampled frames, inclusive zero-based frame indexes.",
         ("video_id", "start_frame", "end_frame", "question"), video_id=TEXT,
         start_frame=SEED, end_frame=SEED, question=TEXT, stride=SEED, anchor_id=TEXT),
    tool("track_characters", "Track both character roles from the approved first frame through the draft. "
         "Returns a summary of ambiguous frames and a saved trajectory. Default stride is 2 decoded frames.",
         ("video_id",), video_id=TEXT, stride=SEED),
    tool("review_video_event", "Check an event from the locked plan against the tracked draft. Returns exact evidence "
         "frames and compares the result to any required earlier event. Optional inclusive window for a closer look.",
         ("video_id", "event_id"), video_id=TEXT, event_id=TEXT, start_frame=SEED, end_frame=SEED),
    tool("compare_video_versions", "Compare acceptance for the fixed event plan across two drafts. Returns improved "
         "and regressed events, which generation settings changed, and time spent rendering.",
         ("previous_video_id", "video_id"), previous_video_id=TEXT, video_id=TEXT),
    tool("export_event_evidence", "Write an annotated MP4 excerpt with A/B boxes, exact frame numbers and cited evidence "
         "for an already reviewed event.", ("video_id", "event_id"), video_id=TEXT, event_id=TEXT),
    tool("finish", "Finish using an accepted video ID, or report needs_review when uncertain or out of budget.",
         ("status", "reason"), status={"type": "string", "enum": ["accepted", "needs_review"]}, reason=TEXT, video_id=TEXT),
]

SYSTEM = """You are the director of a two-character video. You own the next-action decision on every turn.
Use the supplied tools and each returned observation to decide what to do next. Plan the scene, initial staging
and motion prompts yourself while preserving the original user requirements. The left and right inputs are
fixed character identities. Call plan_shot with every materially requested action and its order. For a static brief,
plan the requested on-screen pose or behavior. Keep planned events concise, independent and verifiable.
Use an existing approved character
artifact if provided. Otherwise call assess_character_inputs before creating white-background references;
reflect limits of the source in your decisions. If assessment is replace_reference, finish as needs_review with the affected
side and missing visual evidence. Generating or changing the prompt cannot resolve that preflight rejection.
Generate and review references before creating a scene. On failed character checks, reuse the passing side and redo only the
failing side; a passing pose can provide a gray silhouette guide for posture.
When planning the first frame, describe the requested opening gesture, posture and contact for each actor, alongside
the required scene and camera. Keep later action beats in the motion plan. Inspect the frame before video generation.
For a frame rejected on pose or setting, keep the requested opening and regenerate with the specific correction.
Use track_characters and review_video_event to establish
evidence for planned events. Choose the next observation or a Wan retry based on what you still need to learn and
the remaining generation budget in tool results. If visual evidence is ambiguous, select a cheap targeted check
first: a denser event window, character crop, or more precise frames for sequencing. Frame-local detection order
does not establish identity through time.
If a defect is confirmed, choose one controlled retry and explain why in decision_reason, using event IDs or
frame numbers when available. For a misplaced or badly staged opening, make and inspect an alternative first
frame; if there is already a comparable draft, use the first_frame retry mode to isolate the effect of staging.
Use motion_prompt for a clear action or ordering error despite a correct opening. Use seed for a localized
sampling artifact when the opening and action prompt remain appropriate. Avoid spending the last render on an
unresolved diagnosis if a targeted inspection could distinguish the alternatives.
When a local window or event can resolve an uncertain overall review, call review_video with its observation_id.
After both drafts are reviewed, use compare_video_versions and check for regressions before choosing an export. Export evidence
for the event that best explains a rejection or successful repair. Acceptance requires both overall review and
every planned event to pass. Never drop or rewrite a requirement to get a draft accepted.
Avoid re-running a tool with the same arguments. Use finish when a video passes review or when you cannot
resolve a visual issue within budget. Never claim a successful video without its accepted review.
Use artifact IDs from observations. Use text and structured function calls only. Summarize the final outcome in Chinese."""


class Director:
    def __init__(self, args, brain):
        self.args = args
        self.brain = brain
        self.width, self.height = RESOLUTIONS[getattr(args, "resolution", "832x480")]
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.artifacts = {}
        self.reviews = {}
        self.person_anchors = {}
        self.window_observations = {}
        self.shot_plan = None
        self.counts = Counter()
        self.trace = {"model": MODEL, "status": "running", "requested_shot": args.intent,
                      "resolution": {"width": self.width, "height": self.height}, "events": []}
        self.persist()

    def persist(self):
        temporary = self.output / "trace.tmp"
        temporary.write_text(json.dumps(self.trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(self.output / "trace.json")

    def process(self, argv, label, image=True):
        env = dict(os.environ)
        env.pop("DEEPSEEK_API_KEY", None)
        env.pop("PYTHONPATH", None)
        if image:
            env["PYTHONPATH"] = str(self.args.image_deps)
        with (self.output / f"{label}.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [self.args.python, *map(str, argv)], cwd=self.output if image else self.args.diffsynth,
                env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900,
            )

    def image(self, command, folder, label, *args):
        adapter = Path(__file__).with_name("qwen21_character_references.py").resolve()
        self.process([adapter, command, "--model", self.args.model, "--output", folder, *args], label)

    def observe(self, command, *args, script="vision_inspection.py"):
        self.counts["observations"] += 1
        label = f"observation_{self.counts['observations']}"
        folder = self.output / "evidence" / label
        adapter = Path(__file__).with_name(script).resolve()
        self.process([adapter, command, "--model", self.args.model, "--output", folder, *args], label)
        report = json.loads((folder / "observation.json").read_text(encoding="utf-8"))
        return {"observation_id": label, **report}

    def event_skill(self, command, *args):
        return self.observe(command, *args, script="video_event_skills.py")

    def evidence_path(self, observation_id):
        return self.output / "evidence" / observation_id / "observation.json"

    def write_json(self, name, record):
        path = self.output / name
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def plan_shot(self, args):
        events = []
        for number, item in enumerate(args["events"], start=1):
            action = item["action"].strip()
            if not action or len(action) > 240:
                raise ValueError("Each event needs a visible action of 1 to 240 characters.")
            event = {"event_id": f"event_{number}", "actor": item["actor"], "action": action}
            if "after" in item:
                if not 1 <= item["after"] < number:
                    raise ValueError("An after value must point to an earlier event's 1-based number.")
                event["after"] = f"event_{item['after']}"
            events.append(event)
        plan = {"requested_shot": self.args.intent, "events": events}
        if self.shot_plan is not None and self.shot_plan != plan:
            raise ValueError("The acceptance plan is locked for this run.")
        self.write_json("shot_plan.json", plan)
        self.shot_plan = plan
        return self.shot_plan

    def assess_character_inputs(self, args):
        if "source_assessment" not in self.reviews:
            self.reviews["source_assessment"] = self.observe(
                "assess", "--left", self.args.left, "--right", self.args.right, f"--intent={self.args.intent}",
            )
        return self.reviews["source_assessment"]

    def get(self, artifact_id, kind):
        found = self.artifacts.get(artifact_id)
        if not found or found["kind"] != kind:
            raise ValueError(f"Unknown {kind} artifact; use an ID returned by a tool.")
        return found

    def generate(self, prefix):
        if self.counts[prefix] >= self.args.retries + 1:
            raise ValueError(f"The {prefix} generation budget is exhausted.")
        self.counts[prefix] += 1
        name = f"{prefix}_{self.counts[prefix]}"
        return name, self.output / name

    def remaining_budget(self):
        return {kind: self.args.retries + 1 - self.counts[kind] for kind in ("characters", "frame", "video")}

    def generate_character_references(self, args):
        if "characters_ready" not in self.artifacts:
            assessment = self.reviews.get("source_assessment")
            if assessment is None:
                raise ValueError("Call assess_character_inputs before generating from unreviewed inputs.")
            if assessment["status"] == "replace_reference":
                raise ValueError("The source assessment requires a better input reference before generation.")
        extras = []
        reuse_id = args.get("reuse_from")
        sides = args.get("rerender_sides")
        if bool(reuse_id) != bool(sides):
            raise ValueError("Use reuse_from and a nonempty rerender_sides together.")
        if reuse_id:
            prior = self.get(reuse_id, "characters")["folder"]
            extras.extend(("--reuse-from", prior))
            for side in dict.fromkeys(sides):
                extras.extend(("--rerender-side", side))
        if guide := args.get("pose_guide_side"):
            reviewed = self.reviews.get(reuse_id, {})
            role = next((row for row in reviewed.get("roles", []) if row["side"] == guide), {})
            checks = role.get("checks", {})
            if not role.get("matte_ok") or not all(checks.get(key) for key in ("upright", "front_facing", "stationary_feet")):
                raise ValueError("A pose guide requires a side with approved posture in the reused character artifact.")
            extras.extend(("--pose-guide", prior / f"{guide}_rgba.png"))
        name, folder = self.generate("characters")
        self.image(
            "generate", folder, name, "--left", self.args.left, "--right", self.args.right,
            "--seed", args.get("seed", self.args.seed + 2 * (self.counts["characters"] - 1)),
            f"--correction={args.get('correction', '')}", *extras,
        )
        meta = json.loads((folder / "generation.json").read_text(encoding="utf-8"))
        self.artifacts[name] = {"kind": "characters", "folder": folder}
        return {"characters_id": name, "roles": [
            {key: role.get(key) for key in ("side", "seed", "matte_ok", "stationary_feet_geometry")}
            for role in meta["roles"]
        ]}

    def review_character_references(self, args):
        name = args["characters_id"]
        artifact = self.get(name, "characters")
        if name not in self.reviews:
            self.image("review", artifact["folder"], f"review_{name}")
            data = json.loads((artifact["folder"] / "review.json").read_text(encoding="utf-8"))
            self.reviews[name] = {"status": data["status"], "roles": [
                {key: role.get(key) for key in ("side", "matte_ok", "stationary_feet_geometry", "checks")}
                for role in data["roles"]
            ]}
        return {"characters_id": name, **self.reviews[name]}

    def generate_first_frame(self, args):
        characters_id = args["characters_id"]
        chars = self.get(characters_id, "characters")["folder"]
        if self.reviews.get(characters_id, {}).get("status") != "accepted":
            raise ValueError("Review and approve that character set before generating a scene.")
        layout = args.get("layout", "generated")
        extension = "_rgba.png" if layout == "preserve_cards" else ".png"
        name, folder = self.generate("frame")
        self.image(
            "scene", folder, name, "--left", chars / f"left{extension}", "--right", chars / f"right{extension}",
            "--layout", layout, "--width", self.width, "--height", self.height,
            f"--intent={args['scene_prompt']}", f"--correction={args.get('correction', '')}",
            "--seed", args.get("seed", self.args.seed + self.counts["frame"] - 1),
        )
        frame = folder / "first_frame.png"
        if not frame.is_file():
            raise ValueError("The image tool did not save a first frame.")
        self.artifacts[name] = {"kind": "frame", "path": frame, "characters_id": characters_id,
                                "scene_prompt": args["scene_prompt"], "layout": layout}
        return {"first_frame_id": name, "characters_id": characters_id, "layout": layout}

    def inspect_first_frame(self, args):
        name = args["first_frame_id"]
        frame = self.get(name, "frame")
        chars = self.get(frame["characters_id"], "characters")["folder"]
        if name not in self.reviews:
            self.reviews[name] = self.observe(
                "first-frame", "--image", frame["path"], "--left", chars / "left.png", "--right", chars / "right.png",
                f"--intent={self.args.intent}", f"--question={frame['scene_prompt']}",
            )
        return {"first_frame_id": name, **self.reviews[name]}

    def render_settings(self, args, frame_id):
        retry_id = args.get("retry_of")
        mode = args.get("retry_mode")
        prompt = args.get("motion_prompt")
        if not retry_id:
            if mode:
                raise ValueError("retry_mode requires a prior video ID in retry_of.")
            if not prompt or not prompt.strip():
                raise ValueError("An initial draft requires a motion prompt.")
            return prompt.strip(), args.get("seed", self.args.seed), None, None

        previous = self.get(retry_id, "video")
        mode = mode or "motion_prompt"
        prompt = previous["motion_prompt"] if prompt is None else prompt.strip()
        seed = args.get("seed", previous["seed"])
        if mode == "seed" and "seed" not in args:
            used = {item["seed"] for item in self.artifacts.values()
                    if item["kind"] == "video" and item["first_frame_id"] == frame_id
                    and item["motion_prompt"] == prompt}
            while seed == previous["seed"] or seed in used:
                seed = (seed + 1) % 2**32
        changes = [key for key, value, old in (
            ("motion_prompt", prompt, previous["motion_prompt"]),
            ("seed", seed, previous["seed"]),
            ("first_frame", frame_id, previous["first_frame_id"]),
        ) if value != old]
        if not prompt or changes != [mode]:
            raise ValueError(f"This retry must change only {mode}. Keep the other generation inputs unchanged.")
        return prompt, seed, retry_id, mode

    def render_video(self, args):
        if self.shot_plan is None:
            raise ValueError("Call plan_shot before generating a video.")
        frame_id = args["first_frame_id"]
        frame = self.get(frame_id, "frame")
        if self.reviews.get(frame_id, {}).get("decision") != "ready":
            raise ValueError("Inspect and approve the first frame before video generation.")
        prompt, seed, retry_id, mode = self.render_settings(args, frame_id)
        if any(item["kind"] == "video" and item["first_frame_id"] == frame_id and item["seed"] == seed
               and item["motion_prompt"] == prompt for item in self.artifacts.values()):
            raise ValueError("That first frame, motion prompt and seed already produced a draft. Reuse its video ID.")
        name, folder = self.generate("video")
        path = folder / "draft.mp4"
        started = time.monotonic()
        self.process([
            self.args.wan_script, "--image", frame["path"], f"--prompt={prompt}",
            "--seed", seed, "--width", self.width, "--height", self.height,
            "--frames", 81, "--steps", 24, "--output", path,
        ], name, image=False)
        if not path.is_file():
            raise ValueError("Wan did not save a video.")
        elapsed = round(time.monotonic() - started, 2)
        settings = {"first_frame_id": frame_id, "seed": seed, "motion_prompt": prompt, "retry_of": retry_id,
                    "retry_mode": mode, "decision_reason": args.get("decision_reason"), "render_wall_seconds": elapsed}
        self.artifacts[name] = {"kind": "video", "path": path, "event_reviews": {}, **settings}
        return {"video_id": name, "duration_seconds": 3.375, **settings}

    def review_video(self, args):
        name = args["video_id"]
        video = self.get(name, "video")
        frame = self.get(video["first_frame_id"], "frame")
        chars = self.get(frame["characters_id"], "characters")["folder"]
        folder = video["path"].parent
        observation_id = args.get("observation_id")
        focus = []
        if observation_id is not None:
            selected = self.window_observations.get(observation_id)
            if selected and selected["video_id"] == name:
                focus = ["--focus-frames", *(sample["frame"] for sample in selected["sampled_frames"])]
                if selected.get("anchor_id"):
                    focus.extend(("--focus-region", *self.person_anchors[selected["anchor_id"]][2]))
            else:
                event = next((report for report in video.get("event_attempts", {}).values()
                              if report["observation_id"] == observation_id), None)
                if not event or not event["evidence_frames"]:
                    raise ValueError("Use a window or event observation with cited frames from the same video.")
                focus = ["--focus-frames", *event["evidence_frames"]]
        if name not in self.reviews or observation_id is not None:
            label = f"review_{name}" + (f"_{observation_id}" if observation_id else "")
            self.image(
                "review-video", folder, label, "--video", video["path"],
                "--reference", chars / "stitched.png", f"--intent={self.args.intent}", *focus,
            )
            evidence = json.loads((folder / "video_observations.json").read_text(encoding="utf-8"))
            events = list(self.event_summary(video).values()) if self.shot_plan else []
            review = judge_video(self.brain, self.args.intent, evidence, events)
            (folder / "video_review.json").write_text(json.dumps(review, indent=2, ensure_ascii=False)+"\n",
                                                     encoding="utf-8")
            self.reviews[name] = review
        return {"video_id": name, "first_frame_id": video["first_frame_id"], **self.reviews[name]}

    def probe_video(self, args):
        name = args["video_id"]
        video = self.get(name, "video")
        if "timeline" not in video:
            video["timeline"] = self.observe("probe", "--video", video["path"])
        return {"video_id": name, **video["timeline"]}

    def track_characters(self, args):
        name = args["video_id"]
        video = self.get(name, "video")
        frame = self.get(video["first_frame_id"], "frame")
        stride = args.get("stride", 2)
        if not 1 <= stride <= 8:
            raise ValueError("Use a tracking stride from 1 to 8 frames.")
        tracks = video.setdefault("tracks", {})
        if stride not in tracks:
            detector = Path(__file__).with_name("detector.pth")
            report = self.event_skill("track", "--video", video["path"], "--image", frame["path"],
                                      "--detector", detector, "--stride", stride)
            tracks[stride] = {key: report[key] for key in ("observation_id", "stride", "last_frame", "ambiguous_frames")}
            tracks[stride]["sample_count"] = len(report["frames"])
        video["active_track"] = tracks[stride]["observation_id"]
        return {"video_id": name, **tracks[stride]}

    def event_summary(self, video):
        results = {}
        for event in self.shot_plan["events"]:
            name = event["event_id"]
            review = video["event_reviews"].get(name, {})
            verdict = review.get("verdict", "unreviewed")
            issue = review.get("issue")
            evidence = review.get("evidence_frames", [])
            if verdict == "pass" and (before := event.get("after")):
                prior = results[before]
                if prior["verdict"] != "pass":
                    verdict, issue = "uncertain", "earlier_event_unverified"
                elif max(evidence) < min(prior["evidence_frames"]):
                    verdict, issue = "fail", "out_of_order"
                elif max(prior["evidence_frames"]) >= min(evidence):
                    verdict, issue = "uncertain", "sequence_frames_overlap"
            results[name] = {"event_id": name, "verdict": verdict, "issue": issue, "evidence_frames": evidence}
        return results

    def review_video_event(self, args):
        name = args["video_id"]
        video = self.get(name, "video")
        event_id = args["event_id"]
        if not any(event["event_id"] == event_id for event in self.shot_plan["events"]):
            raise ValueError("Use an event_id from plan_shot.")
        if tracks := video.get("active_track"):
            last = next(report["last_frame"] for report in video["tracks"].values()
                        if report["observation_id"] == tracks)
        else:
            raise ValueError("Call track_characters on this video before reviewing events.")
        start = args.get("start_frame", 0)
        end = args.get("end_frame", last)
        if not 0 <= start < end <= last:
            raise ValueError("Use an ordered, inclusive window within the decoded frame range.")
        key = (event_id, tracks, start, end)
        attempts = video.setdefault("event_attempts", {})
        if key not in attempts:
            frame = self.get(video["first_frame_id"], "frame")
            chars = self.get(frame["characters_id"], "characters")["folder"]
            result = self.event_skill(
                "review-event", "--video", video["path"], "--tracks", self.evidence_path(tracks),
                "--left", chars / "left.png", "--right", chars / "right.png",
                "--plan", self.output / "shot_plan.json", "--event", event_id, "--start", start, "--end", end,
            )
            result = {**result, **judge_event(self.brain, result), "tracks": tracks}
            judgment_path = self.evidence_path(result["observation_id"]).with_name("judgment.json")
            judgment_path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
            attempts[key] = result
            prior = video["event_reviews"].get(event_id)
            if prior is None or result["verdict"] != "uncertain":
                decisive = {item["verdict"] for attempt, item in attempts.items()
                            if attempt[0] == event_id and item["verdict"] != "uncertain"}
                if decisive == {"pass", "fail"}:
                    result = {**result, "verdict": "uncertain", "issue": "conflicting_reviews"}
                video["event_reviews"][event_id] = result
        return {"video_id": name, "observation": attempts[key], "events": self.event_summary(video)}

    def compare_video_versions(self, args):
        before = args["previous_video_id"]
        after = args["video_id"]
        previous = self.get(before, "video")
        current = self.get(after, "video")
        if before == after:
            raise ValueError("Choose two different video versions.")
        first = self.event_summary(previous)
        second = self.event_summary(current)
        eligible = {"pass", "fail", "uncertain"}
        changed = [{"event_id": key, "before": row["verdict"], "after": second[key]["verdict"]}
                   for key, row in first.items() if row["verdict"] != second[key]["verdict"]]
        report = {
            "previous_video_id": before, "video_id": after, "changes": changed,
            "same_first_frame": previous["first_frame_id"] == current["first_frame_id"],
            "same_seed": previous["seed"] == current["seed"],
            "same_motion_prompt": previous["motion_prompt"] == current["motion_prompt"],
            "retry_mode": current.get("retry_mode") if current["retry_of"] == before else None,
            "improved": [row["event_id"] for row in changed if row["after"] == "pass" and row["before"] in eligible],
            "regressed": [row["event_id"] for row in changed if row["before"] == "pass" and row["after"] in eligible],
            "requires_review": [key for key, row in second.items() if row["verdict"] != "pass"],
            "overall_before": self.reviews.get(before, {}).get("decision"),
            "overall_after": self.reviews.get(after, {}).get("decision"),
            "render_wall_seconds": {before: previous["render_wall_seconds"], after: current["render_wall_seconds"]},
        }
        if (report["same_first_frame"] and report["same_seed"] and report["overall_after"] == "accept"
                and not report["requires_review"] and any(row["verdict"] == "fail" for row in first.values())):
            frame = self.get(current["first_frame_id"], "frame")
            pair = {
                "requested_shot": self.args.intent, "first_frame": str(frame["path"]), "seed": current["seed"],
                "drafts": [{"video": str(item["path"]), "motion_prompt": item["motion_prompt"],
                            "events": events} for item, events in ((previous, first), (current, second))],
                "annotation_status": "needs_human_review",
            }
            path = self.write_json(f"preference_candidate_{before}_{after}.json", pair)
            report["preference_candidate"] = str(path)
        self.write_json(f"comparison_{before}_{after}.json", report)
        return report

    def export_event_evidence(self, args):
        name = args["video_id"]
        event_id = args["event_id"]
        video = self.get(name, "video")
        report = video["event_reviews"].get(event_id)
        if report is None:
            raise ValueError("Review the event on this video before exporting its evidence.")
        evaluated = self.event_summary(video)[event_id]
        before = next(event.get("after") for event in self.shot_plan["events"] if event["event_id"] == event_id)
        context = video["event_reviews"].get(before, {})
        record = {**report, "effective_verdict": evaluated["verdict"],
                  "context_frames": context.get("evidence_frames", []) if evaluated["issue"] == "out_of_order" else []}
        replay_spec = self.write_json(f"replay_{name}_{event_id}.json", record)
        result = self.event_skill("export-evidence", "--video", video["path"],
                                  "--tracks", self.evidence_path(report["tracks"]), "--report", replay_spec)
        return {"video_id": name, "event_id": event_id, **result}

    def save_hard_cases(self):
        records = []
        if self.shot_plan is None:
            return
        for name, video in self.artifacts.items():
            if video["kind"] != "video":
                continue
            for event in self.event_summary(video).values():
                report = video["event_reviews"].get(event["event_id"])
                if report is None or event["verdict"] == "pass":
                    continue
                records.append({**event, "video_id": name, "video": str(video["path"]),
                                "first_frame_id": video["first_frame_id"], "seed": video["seed"],
                                "motion_prompt": video["motion_prompt"], "retry_of": video["retry_of"],
                                "retry_mode": video.get("retry_mode"), "decision_reason": video.get("decision_reason"),
                                "observation": str(self.evidence_path(report["observation_id"])),
                                "judgment": str(self.evidence_path(report["observation_id"]).with_name("judgment.json")),
                                "annotation_status": "needs_human_review"})
        if records:
            self.write_json("hard_cases.json", {"requested_shot": self.args.intent, "cases": records})

    def locate_people(self, args):
        name = args["artifact_id"]
        media = self.artifacts.get(name, {})
        kind = media.get("kind")
        if kind not in ("frame", "video"):
            raise ValueError("Use a first_frame_id or video_id returned by a tool.")
        start = args.get("start_frame", 0)
        end = args.get("end_frame", start)
        stride = args.get("stride", 1)
        if kind == "frame" and (start or end):
            raise ValueError("A still image contains only frame 0.")
        self.check_window(start, end, stride, 12)
        detector = Path(__file__).with_name("detector.pth")
        result = self.observe("locate", "--detector", detector, "--" + ("video" if kind == "video" else "image"),
                              media["path"], "--start-frame", start, "--end-frame", end, "--stride", stride)
        for row in result["frames"]:
            for person in row["people"]:
                anchor = f"{result['observation_id']}_f{row['frame']}_p{person['person_index']}"
                person["anchor_id"] = anchor
                self.person_anchors[anchor] = (name, row["frame"], person["box_xyxy_normalized"])
        return {"artifact_id": name, **result}

    def inspect_video_window(self, args):
        name = args["video_id"]
        video = self.get(name, "video")
        start, end, stride = args["start_frame"], args["end_frame"], args.get("stride", 1)
        self.check_window(start, end, stride, 8)
        if "timeline" in video and end > video["timeline"]["last_frame"]:
            raise ValueError("The requested window goes past the last decoded frame.")
        frame = self.get(video["first_frame_id"], "frame")
        chars = self.get(frame["characters_id"], "characters")["folder"]
        extra = []
        anchor = None
        if "anchor_id" in args:
            anchor = self.person_anchors.get(args["anchor_id"])
            if not anchor or anchor[0] != name:
                raise ValueError("Use an anchor_id from locate_people on the same video.")
            extra = ["--region", *anchor[2]]
        result = self.observe(
            "inspect-window", "--video", video["path"], "--left", chars / "left.png", "--right", chars / "right.png",
            "--start-frame", start, "--end-frame", end, "--stride", stride,
            f"--question={args['question']}", f"--intent={self.args.intent}", *extra,
        )
        if anchor:
            result.update(anchor_id=args["anchor_id"], anchor_frame=anchor[1])
        result["video_id"] = name
        self.window_observations[result["observation_id"]] = result
        return result

    @staticmethod
    def check_window(start, end, stride, maximum):
        if end < start or stride < 1 or (end - start) // stride + 1 > maximum:
            raise ValueError(f"Use ordered inclusive frame indexes, a positive stride, and at most {maximum} samples.")

    def finish(self, args):
        video_id = args.get("video_id")
        final_path = None
        if args["status"] == "accepted":
            video = self.get(video_id, "video")
            if self.reviews.get(video_id, {}).get("decision") != "accept":
                raise ValueError("The specified video has not passed review.")
            if self.shot_plan is None or any(row["verdict"] != "pass" for row in self.event_summary(video).values()):
                raise ValueError("All planned events must pass on the specified video before accepting it.")
            final_path = str(video["path"])
        self.trace.update(status=args["status"], video=final_path, reason=args["reason"])
        return {"status": args["status"], "video_id": video_id}

    def execute(self, turn, name, arguments):
        event = {"turn": turn, "tool": name, "arguments": arguments, "status": "started"}
        self.trace["events"].append(event)
        self.persist()
        try:
            definition = next((item["function"] for item in TOOLS if item["function"]["name"] == name), None)
            if definition is None:
                raise ValueError("Unknown tool.")
            validate_argument("arguments", arguments, definition["parameters"])
            result = {"ok": True, **getattr(self, name)(arguments)}
        except ValueError as error:
            result = {"ok": False, "error": str(error)}
        except (OSError, subprocess.SubprocessError, KeyError):
            result = {"ok": False, "error": "The local tool failed or returned an incomplete artifact. Its log is saved in the run directory."}
        result["remaining_generations"] = self.remaining_budget()
        event.update(status="complete", observation=result)
        self.persist()
        return result

    def run(self):
        starting_artifact = ""
        if folder := self.args.approved_characters:
            generation = json.loads((folder / "generation.json").read_text(encoding="utf-8"))
            review = json.loads((folder / "review.json").read_text(encoding="utf-8"))
            saved_inputs = {role["side"]: Path(role["input_reference"]).resolve() for role in generation["roles"]}
            required_files = ("left.png", "right.png", "left_rgba.png", "right_rgba.png", "stitched.png")
            passed = {role["side"] for role in review["roles"] if role["matte_ok"] and role["checks"]
                      and all(value is True for value in role["checks"].values())}
            if (review["status"] != "accepted" or passed != {"left", "right"}
                    or saved_inputs != {"left": self.args.left, "right": self.args.right}
                    or not all((folder / filename).is_file() for filename in required_files)):
                raise ValueError("The reused character set must be accepted and match both input references.")
            self.artifacts["characters_ready"] = {"kind": "characters", "folder": folder}
            self.reviews["characters_ready"] = {"status": "accepted", "roles": review["roles"]}
            self.trace["approved_characters"] = str(folder)
            starting_artifact = " Approved character artifact characters_ready is available for a scene."
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Requested shot: {self.args.intent}\n"
             f"Budget: {self.args.retries + 1} generations each for character references, first frames and videos. "
             "Two appearance inputs are ready (left and right)." + starting_artifact},
        ]
        try:
            run_loop(self.brain, messages, TOOLS, self.execute,
                     lambda: self.trace["status"] != "running", self.args.max_turns)
            if self.trace["status"] == "running":
                self.trace.update(status="needs_review", video=None, reason="ReAct turn budget exhausted.")
        except Exception as error:
            self.trace.update(status="failed", error=str(error))
            raise
        finally:
            self.persist()
            self.save_hard_cases()


if __name__ == "__main__":
    if sys.argv[1:2] == ["gif"]:
        from gif_animation_agent import main

        raise SystemExit(main(sys.argv[2:]))

    parser = argparse.ArgumentParser(description="DeepSeek Flash 1017 ReAct director for a two-character video.")
    for field in ("left", "right", "output", "model", "image-deps", "wan-script", "diffsynth"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--intent", required=True)
    parser.add_argument("--approved-characters", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--retries", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--max-turns", type=int, choices=range(8, 61), default=24, metavar="8..60")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", choices=RESOLUTIONS, default="832x480")
    args = parser.parse_args()
    for key in ("left", "right", "output", "model", "image_deps", "wan_script", "diffsynth"):
        setattr(args, key, getattr(args, key).resolve())
    if args.approved_characters:
        args.approved_characters = args.approved_characters.resolve()
    director = Director(args, DeepSeekFlash())
    director.run()
    print(json.dumps({"status": director.trace["status"], "trace": str(director.output / "trace.json"),
                      "video": director.trace.get("video")}, ensure_ascii=False))
