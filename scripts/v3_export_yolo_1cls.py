"""Export a clean, Ultralytics-ready 1-class (`0: person`) YOLO dataset.

Reads:
  - outputs/experiments/dual_v3/registry/dataset_catalog/train_yolo_master.jsonl
  - outputs/experiments/dual_v3/registry/dataset_catalog/val_yolo_frozen.jsonl

Writes strictly under:
  - outputs/experiments/dual_v3/preprocessed/yolo_ready_1cls/

Uses NTFS hardlinks (os.link) for images (zero duplication) and writes fresh
standardized 1-class `.txt` label files without mutating any source files.
Does NOT start GPU training or modify default weights.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import shutil

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
OUT = ROOT / "outputs/experiments/dual_v3/preprocessed/yolo_ready_1cls"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def resolve_label_path(row: dict) -> Path | None:
    if row.get("label_path"):
        p = Path(row["label_path"])
        return p if p.is_file() else None
    img = Path(row["path"])
    if row.get("source") == "sea_drones_see":
        p = img.with_suffix(".txt")
        return p if p.is_file() else None
    parts = list(img.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        p = Path(*parts).with_suffix(".txt")
        return p if p.is_file() else None
    p = img.with_suffix(".txt")
    return p if p.is_file() else None


def allowed_classes_for(source_or_pool: str) -> set[int]:
    if source_or_pool == "sea_drones_see":
        return {0}  # 0=swimmer only; drop 1=boat, 2=jetski, 3=life_saving_appliances, 4=buoy
    if source_or_pool in {
        "det:traindata2_train",
        "det:dst1005_train",
        "det:skpalu_train",
        "det:ai_drone_lifeguard_train",
        "detection_external_eval",
    }:
        return {0, 1, 2}  # all verified human/swimmer/drowning classes
    return {0}


def clip_box(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float] | None:
    x1 = max(0.0, cx - w / 2.0)
    y1 = max(0.0, cy - h / 2.0)
    x2 = min(1.0, cx + w / 2.0)
    y2 = min(1.0, cy + h / 2.0)
    nw = x2 - x1
    nh = y2 - y1
    if nw <= 1e-5 or nh <= 1e-5:
        return None
    ncx = (x1 + x2) / 2.0
    ncy = (y1 + y2) / 2.0
    if not (0.0 <= ncx <= 1.0 and 0.0 <= ncy <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
        return None
    return ncx, ncy, nw, nh


def standardize_label(lbl_path: Path, keep_classes: set[int]) -> tuple[list[str], int, int]:
    lines_out: list[str] = []
    dropped_cls = 0
    dropped_bad = 0
    for raw in lbl_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = raw.strip().split()
        if not parts:
            continue
        try:
            cls = int(float(parts[0]))
        except ValueError:
            dropped_bad += 1
            continue
        if cls not in keep_classes:
            dropped_cls += 1
            continue
        if len(parts) != 5:
            dropped_bad += 1
            continue
        try:
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            dropped_bad += 1
            continue
        box = clip_box(cx, cy, w, h)
        if box is None:
            dropped_bad += 1
            continue
        lines_out.append(f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
    return lines_out, dropped_cls, dropped_bad


def link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def export_split(
    split_name: str,
    rows: list[dict],
    source_key: str,
    exclude_shas: set[str] | None = None,
) -> tuple[dict, set[str]]:
    img_dir = OUT / "images" / split_name
    lbl_dir = OUT / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    seen_shas: set[str] = set()
    by_source = Counter()

    for idx, r in enumerate(rows):
        h = r["sha256"]
        if exclude_shas and h in exclude_shas:
            stats["skipped_holdout_overlap"] += 1
            continue
        if h in seen_shas:
            stats["skipped_duplicate"] += 1
            continue
        if split_name == "train" and not r.get("has_label"):
            stats["skipped_unlabeled"] += 1
            continue

        img_src = Path(r["path"])
        if not img_src.is_file():
            stats["missing_image"] += 1
            continue
        lbl_src = resolve_label_path(r)
        if lbl_src is None:
            stats["missing_label"] += 1
            continue

        src_tag = r.get(source_key, "unknown")
        keep = allowed_classes_for(src_tag)
        ylines, d_cls, d_bad = standardize_label(lbl_src, keep)
        stats["dropped_non_person_boxes"] += d_cls
        stats["dropped_malformed_boxes"] += d_bad
        if src_tag == "sea_drones_see":
            stats["sea_non_swimmer_boxes_dropped"] += d_cls

        ext = img_src.suffix.lower() if img_src.suffix else ".jpg"
        stem = f"{idx:06d}_{h[:12]}"
        img_dst = img_dir / f"{stem}{ext}"
        lbl_dst = lbl_dir / f"{stem}.txt"

        mode = link_or_copy(img_src, img_dst)
        stats[f"link_{mode}"] += 1
        lbl_dst.write_text("\n".join(ylines) + ("\n" if ylines else ""), encoding="utf-8", newline="\n")

        seen_shas.add(h)
        by_source[src_tag] += 1
        stats["exported_images"] += 1
        stats["total_boxes"] += len(ylines)
        if not ylines:
            stats["empty_negative_images"] += 1

    return {
        "split": split_name,
        "exported_images": stats["exported_images"],
        "total_boxes": stats["total_boxes"],
        "empty_negative_images": stats["empty_negative_images"],
        "stats": dict(stats),
        "by_source": dict(sorted(by_source.items())),
    }, seen_shas


def write_yaml(path: Path, root_posix: str, val_entry: str | list[str]) -> None:
    if isinstance(val_entry, list):
        val_block = "val:\n" + "".join(f"  - {v}\n" for v in val_entry)
    else:
        val_block = f"val: {val_entry}\n"
    text = (
        f"path: {root_posix}\n"
        f"train: images/train\n"
        f"{val_block}"
        f"nc: 1\n"
        f"names:\n"
        f"  0: person\n"
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(CAT / "train_yolo_master.jsonl")
    val_rows = read_jsonl(CAT / "val_yolo_frozen.jsonl")
    all_holdout_shas = {r["sha256"] for r in val_rows}

    val_aerial_rows = [r for r in val_rows if r.get("pool") == "project_aerial_val"]
    val_surface_rows = [r for r in val_rows if r.get("pool") == "project_surface_val"]
    val_external_rows = [r for r in val_rows if r.get("pool") == "detection_external_eval"]

    train_sum, train_shas = export_split("train", train_rows, "source", exclude_shas=all_holdout_shas)
    aerial_sum, aerial_shas = export_split("val_aerial", val_aerial_rows, "pool")
    surface_sum, surface_shas = export_split("val_surface", val_surface_rows, "pool")
    external_sum, external_shas = export_split("val_external", val_external_rows, "pool")

    # Strict leakage checks
    overlap_all_holdout = len(train_shas & all_holdout_shas)
    overlap_aerial = len(train_shas & aerial_shas)
    overlap_surface = len(train_shas & surface_shas)
    overlap_external = len(train_shas & external_shas)

    root_posix = OUT.resolve().as_posix()
    write_yaml(OUT / "dataset.yaml", root_posix, ["images/val_aerial", "images/val_surface"])
    write_yaml(OUT / "dataset_aerial_val.yaml", root_posix, "images/val_aerial")
    write_yaml(OUT / "dataset_surface_val.yaml", root_posix, "images/val_surface")
    write_yaml(OUT / "dataset_external_val.yaml", root_posix, "images/val_external")

    free_gib = round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2)
    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_root": root_posix,
        "nc": 1,
        "names": {"0": "person"},
        "splits": {
            "train": train_sum,
            "val_aerial": aerial_sum,
            "val_surface": surface_sum,
            "val_external": external_sum,
        },
        "leakage_checks": {
            "train_vs_all_frozen_holdouts": overlap_all_holdout,
            "train_vs_val_aerial": overlap_aerial,
            "train_vs_val_surface": overlap_surface,
            "train_vs_val_external": overlap_external,
        },
        "disk_free_gib": free_gib,
        "yamls": [
            "dataset.yaml",
            "dataset_aerial_val.yaml",
            "dataset_surface_val.yaml",
            "dataset_external_val.yaml",
        ],
    }
    (OUT / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({
        "train_images": train_sum["exported_images"],
        "train_boxes": train_sum["total_boxes"],
        "train_empty_neg": train_sum["empty_negative_images"],
        "sea_non_swimmer_dropped": train_sum["stats"].get("sea_non_swimmer_boxes_dropped", 0),
        "val_aerial": aerial_sum["exported_images"],
        "val_surface": surface_sum["exported_images"],
        "val_external": external_sum["exported_images"],
        "missing_labels": {k: summary["splits"][k]["stats"].get("missing_label", 0) for k in summary["splits"]},
        "leakage_checks": summary["leakage_checks"],
        "disk_free_gib": free_gib,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
