"""Stage the 6 new H.264 normal-swimming / water-play / coastal-diving videos from
Downloads/正常 as Round 8 (r8) and generate the self-contained HTML5 sparse keyframe
annotator (annotate_r8_user/index.html).

Pure CPU/disk task; leaves Downloads originals and all R6/R7/default files untouched.
Checks SHA-256 against R6, R7, train_video_raw_inventory.jsonl, and protected holdouts.
Exports keyframes_r8.json (schema_version: "r8_keyframes_v1").
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from scripts.historical_holdouts import protection
from v3_stage_r7_annotator import (
    load_raw_inventory_shas,
    probe_video,
    render_html as render_r7_html,
    sha256_file,
)

SRC_DIR = Path(os.environ.get("DRONE_RESCUE_IMPORT_DIR", "")) if os.environ.get("DRONE_RESCUE_IMPORT_DIR") else None
ACQ = ROOT / "outputs/experiments/dual_v3/acquisition/user_normal_20261225"
R6_MANIFEST = ROOT / "outputs/experiments/dual_v3/acquisition/user_drowning_20261224/manifest.json"
R7_MANIFEST = ROOT / "outputs/experiments/dual_v3/acquisition/user_batch_20261225/manifest.json"
OUT_DIR = ROOT / "outputs/experiments/dual_v3/supervised_v4/annotate_r8_user"
OUT_HTML = OUT_DIR / "index.html"


def _load_manifest_shas(path: Path, tag: str) -> dict[str, str]:
    if not path.is_file():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {str(r["sha256"]).lower(): f"{tag}:{r['stem']}" for r in rows if r.get("sha256")}


def stage_videos() -> list[dict]:
    if SRC_DIR is None or not SRC_DIR.is_dir():
        raise FileNotFoundError(
            "Set DRONE_RESCUE_IMPORT_DIR to the local R8 video directory before running this staging script."
        )
    sources = sorted(SRC_DIR.glob("*.mp4"), key=lambda p: p.name)
    if not sources:
        raise RuntimeError(f"No .mp4 files found in {SRC_DIR}")

    seen_shas = {}
    seen_shas.update(_load_manifest_shas(R6_MANIFEST, "R6"))
    seen_shas.update(_load_manifest_shas(R7_MANIFEST, "R7"))
    raw_shas = load_raw_inventory_shas()
    holdout_info = protection(ROOT / "outputs/joint", ())
    blocked_hashes = set(holdout_info["blocked"]["hash"])

    ACQ.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for idx, src in enumerate(sources, start=1):
        stem = f"ub8_{idx:02d}"
        dst = ACQ / f"{stem}.mp4"
        digest = sha256_file(src).lower()

        if digest in blocked_hashes:
            raise RuntimeError(f"PROTECTED HOLDOUT COLLISION: {src.name} matches {digest}")
        if digest in seen_shas:
            raise RuntimeError(f"DUPLICATE: {src.name} matches {seen_shas[digest]} ({digest})")

        if not dst.is_file() or sha256_file(dst).lower() != digest:
            shutil.copy2(src, dst)

        meta = probe_video(dst)
        entry = {
            "stem": stem,
            "path": str(dst.resolve()),
            "sha256": digest,
            "bytes": dst.stat().st_size,
            "source_group": f"user_normal_r8:{stem}",
            "original_name": src.name,
            "already_in_raw_inventory": digest in raw_shas,
            "origin": "user_normal_20261225",
            "blind": False,
            "default_role": "normal_swim_neg",
            "codec": meta["codec"],
            "width": meta["width"],
            "height": meta["height"],
            "fps": meta["fps"],
            "frame_count": meta["frame_count"],
            "duration": meta["duration"],
        }
        manifest.append(entry)

    (ACQ / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def build_ui_videos(manifest: list[dict]) -> list[dict]:
    items = []
    for row in manifest:
        path = Path(row["path"])
        rel_src = f"../../acquisition/user_normal_20261225/{path.name}"
        items.append({
            "stem": row["stem"],
            "sha256": row["sha256"],
            "source_group": row["source_group"],
            "title": row["original_name"],
            "src": rel_src,
            "default_role": row["default_role"],
            "width": row["width"],
            "height": row["height"],
            "fps": row["fps"],
            "frame_count": row["frame_count"],
            "duration": row["duration"],
        })
    items.sort(key=lambda x: x["stem"])
    return items


def render_r8_html(videos: list[dict]) -> str:
    html = render_r7_html(videos)
    replacements = [
        ("R7 新增真实溺水/野泳视频稀疏关键帧标注工具", "R8 新增户外正常游泳/跳水负样本稀疏关键帧标注工具"),
        ("极简 3 步操作（R7）：", "极简 3 步操作（R8）："),
        ("dual_v3_r7_keyframes_v1", "dual_v3_r8_keyframes_v1"),
        ("r7_keyframes_v1", "r8_keyframes_v1"),
        ("keyframes_r7.json", "keyframes_r8.json"),
        ("addTrack(curVideo().default_role || 'distress_pos')", "addTrack(curVideo().default_role || 'normal_swim_neg')"),
    ]
    for old, new in replacements:
        html = html.replace(old, new)
    return html


def main() -> None:
    manifest = stage_videos()
    videos = build_ui_videos(manifest)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(render_r8_html(videos), encoding="utf-8", newline="\n")
    print(f"Staged {len(manifest)} videos -> {ACQ}")
    print(f"Wrote {OUT_HTML} ({len(videos)} videos)")
    for row in manifest:
        print(
            f"  {row['stem']} | {row['default_role']:15s} | "
            f"{row['width']}x{row['height']} {row['fps']}fps {row['duration']}s | "
            f"codec={row['codec']} | inv={row['already_in_raw_inventory']} | {row['original_name']}"
        )


if __name__ == "__main__":
    main()
