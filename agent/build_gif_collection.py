"""Assemble a local gallery and a verified ZIP for the generated GIF collection."""

import argparse
from collections import Counter
import hashlib
from html import escape
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


def sha256(path):
    with path.open("rb") as media:
        digest = hashlib.sha256()
        for block in iter(lambda: media.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect(root):
    catalog = json.loads((root / "catalog.json").read_text(encoding="utf-8-sig"))
    library = root / "library"
    expected = {item["id"] for item in catalog}
    assert len(catalog) == len(expected) == 40
    entries = []
    for case in catalog:
        name = case["id"]
        media = library / "GIF" / f"{name}.gif"
        review = library / "reviews" / f"{name}.json"
        preview = library / "previews" / f"{name}.jpg"
        if not media.is_file() or not review.is_file() or not preview.is_file():
            continue
        report = json.loads(review.read_text(encoding="utf-8"))
        if report["case"]["id"] != name or report["gif"] != media.name:
            raise ValueError(f"Mismatched generation record for {name}")
        with media.open("rb") as source:
            if source.read(6) not in (b"GIF87a", b"GIF89a") or report["metadata"]["frames"] < 2:
                raise ValueError(f"Invalid GIF: {name}")
        entries.append((case, report, media, preview))
    return library, entries


def write_gallery(library, entries):
    checks = {"identity": "形象", "action": "动作", "visual_quality": "画面", "loop": "循环"}
    verdicts = {"pass": "通过", "fail": "有偏差", "uncertain": "待复核"}
    categories = list(dict.fromkeys(case["category"] for case, _, _, _ in entries))
    navigation = " ".join(f'<a href="#section-{i}">{escape(category)}</a>' for i, category in enumerate(categories))
    sections = []
    inventory = []
    for index, category in enumerate(categories):
        cards = []
        for case, report, media, preview in entries:
            if case["category"] != category:
                continue
            title = escape(case["title"])
            style = escape(case["style"])
            file = f"GIF/{media.name}"
            thumbnail = f"previews/{preview.name}"
            metadata = report["metadata"]
            summary = report["review"].get("checks", {})
            duration = metadata["duration_ms"] / 1000
            result = " · ".join(f"{label}{verdicts.get(summary.get(check), '待复核')}" for check, label in checks.items())
            links = " · ".join(
                f'<a href="{escape(url, quote=True)}">素材来源 {n}</a>' for n, url in enumerate(case["sources"], 1)
            )
            credits = escape(case.get("credits", ""))
            cards.append(f"""<article>
  <a class="gif" href="{file}" aria-label="打开 {title}"><img src="{thumbnail}" loading="lazy" alt="{title}"></a>
  <div class="card"><h3><a href="{file}">{title}</a></h3>
  <p>{style} · {duration:.2f} 秒 · {metadata["frames"]} 帧</p>
  <p class="checks">{result}</p>
  <p class="links">{links}{(" · " + credits) if credits else ""}</p></div>
</article>""")
            inventory.append({
                "id": case["id"], "title": case["title"], "category": case["category"], "style": case["style"],
                "gif": file, "duration_ms": metadata["duration_ms"], "frames": metadata["frames"],
                "resolution": [metadata["width"], metadata["height"]], "review": summary,
                "opening_mode": report["opening_mode"], "sources": case["sources"],
                "credits": case.get("credits", ""), "sha256": sha256(media),
            })
        sections.append(f'<section id="section-{index}"><h2>{escape(category)} <small>{len(cards)}</small></h2>'
                        f'<div class="grid">{"".join(cards)}</div></section>')
    summary = Counter(report["status"] for _, report, _, _ in entries)
    head = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GIF 案例集</title>
<style>
:root{color-scheme:light;--bg:#f6f4ef;--card:#fff;--ink:#212b2a;--mute:#58625d;--accent:#2b6154}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1250px;margin:auto;padding:38px 22px 54px}h1{font-size:clamp(2rem,4vw,3rem);line-height:1.12;margin:0 0 10px}
h2{margin:30px 0 14px}h2 small{color:var(--mute);font-weight:400;font-size:.78em;margin-left:.4em}h3{font-size:1rem;margin:0 0 5px}
p{margin:4px 0;color:var(--mute)}a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
nav{display:flex;flex-wrap:wrap;gap:16px;margin:15px 0;padding:10px 0;border-bottom:1px solid #d8ddd2}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(227px,1fr));gap:14px}
article{background:var(--card);border:1px solid #e2e5de;border-radius:12px;overflow:hidden}.gif{display:block;background:#e9ece6}
img{display:block;width:100%;aspect-ratio:5/3;object-fit:contain}.card{padding:11px 12px 13px}
.checks,.links{font-size:.83em}.links{overflow-wrap:anywhere}
</style>"""
    gallery = (f'{head}<main><h1>GIF 案例集</h1><p>{len(entries)} 个成片。点开图片查看完整动图。</p>'
               f'<p>Agent 评审通过 {summary["accepted"]} 个，待复核 {summary["needs_review"]} 个。</p>'
               f'<nav aria-label="案例分类">{navigation}</nav>{"".join(sections)}</main></html>')
    (library / "index.html").write_text(gallery, encoding="utf-8")
    (library / "manifest.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return inventory, summary


def create_archive(library, inventory, archive):
    if len(inventory) != 40 or len({item["sha256"] for item in inventory}) != 40:
        raise ValueError("The archive requires 40 distinct GIFs.")
    if not archive.parent.is_dir():
        raise ValueError(f"Archive destination does not exist: {archive.parent}")
    items = sorted(p for p in library.rglob("*") if p.is_file() and p.suffix != ".part")
    gif_files = {p.relative_to(library).as_posix() for p in items if p.suffix.lower() == ".gif"}
    if gif_files != {entry["gif"] for entry in inventory}:
        raise ValueError("GIF folder does not match the manifest.")
    pending = archive.with_suffix(".zip.part")
    try:
        with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=3) as zip_file:
            for path in items:
                method = ZIP_STORED if path.suffix.lower() in (".gif", ".jpg") else ZIP_DEFLATED
                zip_file.write(path, path.relative_to(library), compress_type=method)
        with ZipFile(pending) as zip_file:
            assert zip_file.testzip() is None
            assert len([name for name in zip_file.namelist() if name.startswith("GIF/") and name.endswith(".gif")]) == 40
            for entry in inventory:
                assert hashlib.sha256(zip_file.read(entry["gif"])).hexdigest() == entry["sha256"]
        pending.replace(archive)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    library, entries = collect(args.collection)
    inventory, summary = write_gallery(library, entries)
    print(len(inventory), dict(summary), library / "index.html")
    if args.archive:
        create_archive(library, inventory, args.archive)
        print(args.archive, args.archive.stat().st_size)


if __name__ == "__main__":
    main()
