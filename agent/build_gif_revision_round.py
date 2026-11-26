"""Build an offline before/after comparison and stage a revised GIF collection."""

import argparse
from collections import Counter, defaultdict
from html import escape
import json
import os
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from build_gif_collection import sha256


CHECKS = {"action": "动作完成度", "loop": "首尾衔接", "identity": "形象", "visual_quality": "画面"}
VERDICTS = {"pass": "通过", "fail": "有偏差", "uncertain": "待复核"}
STRATEGIES = {"motion": "修改动作提示词或时长", "opening": "重做首帧"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def stage_media(source, target, digest=None):
    digest = digest or sha256(source)
    if target.is_file() and sha256(target) == digest:
        return
    pending = target.with_suffix(".part")
    pending.unlink(missing_ok=True)
    try:
        try:
            os.link(source, pending)
        except OSError:
            shutil.copyfile(source, pending)
        if sha256(pending) != digest:
            raise ValueError(f"Hash mismatch: {source}")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def checks(review):
    return "".join(
        f'<li data-verdict="{verdict}"><span>{label}</span> {VERDICTS[verdict]}</li>'
        for key, label in CHECKS.items()
        if (verdict := review.get("checks", {}).get(key, "uncertain")) in VERDICTS
    )


def panel(key, folder, label, revision, chosen):
    marker = ' <span class="chosen">选入合集</span>' if chosen else ""
    media = f"{folder}/{key}.gif"
    return (f'<figure><a href="{media}"><img src="{media}" loading="lazy" alt="{label}"></a>'
            f'<figcaption><h4>{label}{marker}</h4><ul>{checks(revision)}</ul></figcaption></figure>')


def comparison_card(case, report):
    key = case["id"]
    versions = report["comparison"]["versions"]
    selected = report["selected_draft"]
    before = panel(key, "before", "修改前 · 原版", versions["draft-01"], selected == "draft-01")
    if "draft-02" in versions:
        after = panel(key, "candidate", "修改后 · 候选版", versions["draft-02"], selected == "draft-02")
    else:
        after = '<div class="empty">保留原版，本轮没有生成可评审的候选。</div>'
    decisions = "".join(
        f'<li>{STRATEGIES[item["strategy"]]} · '
        f'{CHECKS[item["check"]]} · 帧 {escape(", ".join(map(str, item["evidence_frames"])) or "无")}'
        f'<p>{escape(item["reason"])}</p></li>' for item in report["revisions"]
    )
    ending = "全部通过" if report["status"] == "accepted" else "待复核"
    details = f'<ul>{decisions}</ul>' if decisions else ""
    return (f'<article id="{key}"><h3>{escape(case["title"])}</h3><p>{escape(case["style"])} · {ending}</p>'
            f'<div class="pair">{before}{after}</div>'
            f'<details><summary>查看 DeepSeek 的修订与选片理由</summary>{details}'
            f'<p>{escape(report["comparison"]["reason"])}</p>'
            f'<a href="details/{key}.json">完整评审记录</a></details></article>')


def comparison_page(folder, groups, stats):
    nav = " ".join(f'<a href="#category-{i}">{escape(category)}</a>' for i, category in enumerate(groups))
    sections = "".join(f'<section id="category-{i}"><h2>{escape(group)}</h2>{"".join(cards)}</section>'
                       for i, (group, cards) in enumerate(groups.items()))
    head = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GIF 修订前后对比</title>
<style>
:root{color-scheme:light;--ink:#202724;--soft:#4b5b54;--line:#d5ddd6;--paper:#f2f4f0;--accent:#226047}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:auto;padding:34px 24px 60px}h1{font-size:clamp(2rem,5vw,3rem);margin:0}
h2{margin:28px 0 12px}h3{margin:0;font-size:1.17rem}h4{margin:0;font-size:.98rem}a{color:var(--accent)}p{margin:6px 0;color:var(--soft)}
nav{display:flex;flex-wrap:wrap;gap:14px;padding:12px 0}article{background:white;border:1px solid var(--line);border-radius:12px;margin:0 0 16px;padding:15px}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:11px 0}figure,.empty{margin:0;border:1px solid var(--line);border-radius:8px;overflow:hidden}
figure img{width:100%;aspect-ratio:5/3;object-fit:contain;display:block;background:#e6ebe5}
figcaption{padding:9px 11px}.chosen{font-size:.82rem;font-weight:600;color:var(--accent);margin-left:6px}ul{margin:6px 0;padding-left:1.18em}
figure ul{padding:0;display:flex;flex-wrap:wrap;gap:4px 12px;list-style:none}figure li{font-size:.83rem;color:#8f301a}figure li span{color:var(--soft)}
li[data-verdict="pass"]{color:#226047}li[data-verdict="uncertain"]{color:#755212}.empty{padding:20px;color:var(--soft);display:grid;place-items:center}
details{border-top:1px solid var(--line);padding-top:9px}summary{cursor:pointer;color:var(--accent)}
@media(max-width:620px){main{padding:20px 12px}.pair{gap:6px}article{padding:9px}figcaption{padding:7px}figure ul{display:block}}
</style>"""
    count, before, after = stats["reviewed"], stats["baseline_pass"], stats["selected_pass"]
    page = (f'{head}<main><h1>GIF 修订前后对比</h1><p>已完成 {count}/33 条。'
            f'选修订版 {stats["selected_revision"]} 条，保留原版 {stats["kept_original"]} 条。'
            f'原版和修订版采用同轮评审标准。</p><p>动作通过 {before["action"]} → {after["action"]}。'
            f'首尾衔接通过 {before["loop"]} → {after["loop"]}。点开任一画面可单独查看 GIF。</p>'
            f'<nav aria-label="案例分类">{nav}</nav>{sections}</main></html>')
    pending = folder / "index.part"
    pending.write_text(page, encoding="utf-8")
    pending.replace(folder / "index.html")


def assemble(original, output):
    catalog = read_json(original / "catalog.json")
    original = original / "library"
    manifest = {item["id"]: item["sha256"] for item in read_json(original / "manifest.json")}
    baselines = {row["case"]["id"]: row["sha256"] for row in read_json(output / "baselines.json")}
    if len(baselines) != 33 or len(manifest) != len(catalog) or len(catalog) != 40:
        raise ValueError("Expected the original 40 cases and exactly 33 marked for review.")
    comparison, library = output / "comparison", output / "library"
    for folder in (comparison / "before", comparison / "details", library / "GIF", library / "reviews"):
        folder.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    verdicts = Counter()
    before, after = Counter(), Counter()
    revised, kept, candidates = 0, 0, 0
    for case in catalog:
        key = case["id"]
        old = original / "GIF" / f"{key}.gif"
        record = output / "reviews" / f"{key}.json"
        if key not in baselines:
            report = read_json(original / "reviews" / record.name)
            if report["status"] != "accepted":
                raise ValueError(f"Only previously accepted GIFs can bypass the rerun: {key}")
            winner, digest = old, manifest[key]
        elif record.is_file():
            report = read_json(record)
            audit = report["comparison"]
            versions = audit["versions"]
            chosen = report["selected_draft"]
            digest = baselines[key]
            if (digest != manifest[key] or digest != audit["baseline_sha256"] or report["case"]["id"] != key
                    or report["selection_source"] != "deepseek" or chosen not in versions):
                raise ValueError(f"Revision decision does not match the original GIF: {key}")
            stage_media(old, comparison / "before" / old.name, digest)
            candidate = comparison / "candidate" / old.name
            if "draft-02" in versions:
                if sha256(candidate) != audit["candidate_sha256"]:
                    raise ValueError(f"Unverified revision: {key}")
                candidates += 1
            winner = candidate if chosen == "draft-02" else old
            if chosen == "draft-02":
                digest = audit["candidate_sha256"]
                revised += 1
            else:
                kept += 1
            for check in CHECKS:
                before[check] += versions["draft-01"]["checks"].get(check) == "pass"
                after[check] += versions[chosen]["checks"].get(check) == "pass"
            write_json(comparison / "details" / record.name, report)
            groups[case["category"]].append(comparison_card(case, report))
        else:
            continue
        verdicts[report["status"]] += 1
        stage_media(winner, library / "GIF" / old.name, digest)
        write_json(library / "reviews" / record.name, report)
    stats = {"reviewed": revised + kept, "selected_revision": revised, "kept_original": kept,
             "generated_candidates": candidates, "baseline_pass": dict.fromkeys(CHECKS, 0) | dict(before),
             "selected_pass": dict.fromkeys(CHECKS, 0) | dict(after), "collection_status": dict(verdicts)}
    comparison_page(comparison, groups, stats)
    write_json(output / "catalog.json", catalog)
    write_json(library / "revision-summary.json", stats)
    return stats


def archive(comparison, target, stats):
    if stats["reviewed"] != 33:
        raise ValueError("All 33 comparisons are required before creating the archive.")
    expected = {"before": 33, "candidate": stats["generated_candidates"], "details": 33}
    pending = target.with_suffix(".zip.part")
    try:
        with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=3) as zipped:
            for path in sorted(comparison.rglob("*")):
                if path.is_file() and path.suffix != ".part":
                    method = ZIP_STORED if path.suffix == ".gif" else ZIP_DEFLATED
                    zipped.write(path, path.relative_to(comparison), compress_type=method)
        with ZipFile(pending) as zipped:
            names = zipped.namelist()
            if (zipped.testzip() is not None or "index.html" not in names or
                    any(sum(name.startswith(folder + "/") for name in names) != count
                        for folder, count in expected.items())):
                raise ValueError("The comparison archive failed verification.")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--comparison-archive", type=Path)
    args = parser.parse_args()
    stats = assemble(args.original, args.output)
    print(json.dumps(stats, ensure_ascii=False))
    if args.comparison_archive:
        archive(args.output / "comparison", args.comparison_archive, stats)
        print(args.comparison_archive, args.comparison_archive.stat().st_size)


if __name__ == "__main__":
    main()
