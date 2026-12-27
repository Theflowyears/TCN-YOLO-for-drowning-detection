"""Stream-unpack and standardize the 5 authorized YOLO detection archives.

Outputs strictly under:
    outputs/experiments/dual_v3/preprocessed/yolo_unpacked/<dataset>/{images,labels}/
    outputs/experiments/dual_v3/preprocessed/buoys_neg_labels/

Enforces:
  - Train splits only (never touches val/valid/test inside archives)
  - 1-class normalized YOLO format: `0 cx cy w h` with 0 < w,h <= 1 and 0 <= cx,cy <= 1
  - HydroVigilance conflicting class IDs 1 and 3 dropped; empty-after-drop images skipped
  - Swimmer masks filtered by audit.json (non-empty, error=None, cross_split=False),
    polygon segments converted to tight bounding boxes
  - Zero exact SHA-256 overlap with val_yolo_frozen.jsonl or existing train_yolo_master.jsonl
  - Original .zip archives are preserved untouched
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ACQ = ROOT / "outputs/experiments/dual_v3/acquisition"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
OUT_BASE = ROOT / "outputs/experiments/dual_v3/preprocessed"
OUT = OUT_BASE / "yolo_unpacked"
BUOY_IMG_DIR = ROOT / "data/external/rescue_v2_candidates/buoys/30m"
BUOY_LBL_DIR = OUT_BASE / "buoys_neg_labels"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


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


def format_yolo_line(box: tuple[float, float, float, float]) -> str:
    cx, cy, w, h = box
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def parse_yolo_or_poly(raw_text: str, keep_classes: set[int] | None = None) -> tuple[list[str], int]:
    """Parse YOLO box lines or polygon lines into 1-class `0 cx cy w h` lines."""
    lines_out: list[str] = []
    dropped = 0
    for line in raw_text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            cls = int(float(parts[0]))
        except ValueError:
            dropped += 1
            continue
        if keep_classes is not None and cls not in keep_classes:
            dropped += 1
            continue
        try:
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            dropped += 1
            continue
        if len(coords) == 4:
            box = clip_box(coords[0], coords[1], coords[2], coords[3])
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs = coords[0::2]
            ys = coords[1::2]
            x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
            y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
            if x2 <= x1 or y2 <= y1:
                box = None
            else:
                box = clip_box((x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1)
        else:
            box = None
        if box is None:
            dropped += 1
            continue
        lines_out.append(format_yolo_line(box))
    return lines_out, dropped


def write_pair(ds_dir: Path, stem_safe: str, ext: str, img_bytes: bytes, yolo_lines: list[str]) -> tuple[Path, Path]:
    img_dir = ds_dir / "images"
    lbl_dir = ds_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    img_p = img_dir / f"{stem_safe}{ext}"
    lbl_p = lbl_dir / f"{stem_safe}.txt"
    img_p.write_bytes(img_bytes)
    lbl_p.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8", newline="\n")
    return img_p, lbl_p


def make_safe_name(member: str, idx: int) -> tuple[str, str]:
    p = Path(member)
    ext = p.suffix.lower() if p.suffix else ".jpg"
    stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in p.stem)[:64]
    return f"{idx:06d}_{stem}", ext


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    BUOY_LBL_DIR.mkdir(parents=True, exist_ok=True)

    holdout_shas = {r["sha256"] for r in read_jsonl(CAT / "val_yolo_frozen.jsonl")}
    seen_shas = {r["sha256"] for r in read_jsonl(CAT / "train_yolo_master.jsonl")}

    manifest_rows: list[dict] = []
    per_dataset: dict[str, dict] = {}

    def _record(ds: str, img_p: Path, lbl_p: Path, h: str, boxes: int, member: str, source_tag: str) -> None:
        manifest_rows.append({
            "tier": "D",
            "source": source_tag,
            "dataset": ds,
            "storage": "disk",
            "path": str(img_p.resolve()),
            "label_path": str(lbl_p.resolve()),
            "sha256": h,
            "has_label": True,
            "box_count": boxes,
            "empty_negative": boxes == 0,
            "archive_member": member,
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # 1. deeprescue_drowning-dataset (COCO)
    ds = "deeprescue"
    zp = ACQ / "kaggle/deeprescue_drowning-dataset/v1.zip"
    ds_dir = OUT / ds
    c = Counter()
    with zipfile.ZipFile(zp) as zf:
        coco = json.loads(zf.read("train/_annotations.coco.json"))
        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            anns_by_img[ann["image_id"]].append(ann)
        for idx, im in enumerate(coco.get("images", [])):
            fname = im["file_name"]
            member = f"train/{fname}" if not fname.startswith("train/") else fname
            if member not in zf.namelist():
                c["missing_member"] += 1
                continue
            raw = zf.read(member)
            h = sha256_bytes(raw)
            if h in holdout_shas:
                c["skipped_holdout"] += 1
                continue
            if h in seen_shas:
                c["skipped_duplicate"] += 1
                continue
            w_img, h_img = float(im["width"]), float(im["height"])
            if w_img <= 0 or h_img <= 0:
                c["skipped_bad_dims"] += 1
                continue
            ylines: list[str] = []
            for ann in anns_by_img.get(im["id"], []):
                bx, by, bw, bh = map(float, ann["bbox"])
                box = clip_box((bx + bw / 2.0) / w_img, (by + bh / 2.0) / h_img, bw / w_img, bh / h_img)
                if box is None:
                    c["dropped_boxes"] += 1
                    continue
                ylines.append(format_yolo_line(box))
            if not ylines:
                c["skipped_empty_label"] += 1
                continue
            safe, ext = make_safe_name(member, idx)
            img_p, lbl_p = write_pair(ds_dir, safe, ext, raw, ylines)
            seen_shas.add(h)
            c["written"] += 1
            c["boxes"] += len(ylines)
            _record(ds, img_p, lbl_p, h, len(ylines), member, "unpacked:deeprescue")
    per_dataset[ds] = dict(c)

    # 2. SARD (search-and-rescue/train/)
    ds = "sard"
    zp = ACQ / "kaggle/nikolasgegenava_sard-search-and-rescue/v1.zip"
    ds_dir = OUT / ds
    c = Counter()
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
        train_imgs = sorted(n for n in names if n.startswith("search-and-rescue/train/images/") and n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
        for idx, member in enumerate(train_imgs):
            lbl_member = member.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if lbl_member not in names:
                c["missing_label"] += 1
                continue
            raw = zf.read(member)
            h = sha256_bytes(raw)
            if h in holdout_shas:
                c["skipped_holdout"] += 1
                continue
            if h in seen_shas:
                c["skipped_duplicate"] += 1
                continue
            ylines, dropped = parse_yolo_or_poly(zf.read(lbl_member).decode("utf-8", errors="replace"), keep_classes={0})
            c["dropped_boxes"] += dropped
            if not ylines:
                c["skipped_empty_label"] += 1
                continue
            safe, ext = make_safe_name(member, idx)
            img_p, lbl_p = write_pair(ds_dir, safe, ext, raw, ylines)
            seen_shas.add(h)
            c["written"] += 1
            c["boxes"] += len(ylines)
            _record(ds, img_p, lbl_p, h, len(ylines), member, "unpacked:sard")
    per_dataset[ds] = dict(c)

    # 3. nvbangg yolo-drowning-dataset (images/train/)
    ds = "yolo_drowning"
    zp = ACQ / "kaggle/nvbangg_yolo-drowning-dataset/v1.zip"
    ds_dir = OUT / ds
    c = Counter()
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
        train_imgs = sorted(n for n in names if n.startswith("images/train/") and n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
        for idx, member in enumerate(train_imgs):
            lbl_member = "labels/train/" + member[len("images/train/"):].rsplit(".", 1)[0] + ".txt"
            if lbl_member not in names:
                c["missing_label"] += 1
                continue
            raw = zf.read(member)
            h = sha256_bytes(raw)
            if h in holdout_shas:
                c["skipped_holdout"] += 1
                continue
            if h in seen_shas:
                c["skipped_duplicate"] += 1
                continue
            ylines, dropped = parse_yolo_or_poly(zf.read(lbl_member).decode("utf-8", errors="replace"), keep_classes={0, 1})
            c["dropped_boxes"] += dropped
            if not ylines:
                c["skipped_empty_label"] += 1
                continue
            safe, ext = make_safe_name(member, idx)
            img_p, lbl_p = write_pair(ds_dir, safe, ext, raw, ylines)
            seen_shas.add(h)
            c["written"] += 1
            c["boxes"] += len(ylines)
            _record(ds, img_p, lbl_p, h, len(ylines), member, "unpacked:yolo_drowning")
    per_dataset[ds] = dict(c)

    # 4. HydroVigilance (keep class 0 & 2 only; drop conflicting 1 & 3)
    ds = "hydrovigilance"
    zp = ACQ / "kaggle/usman34_hydrovigilance-uav-flood-vision-dataset/v1.zip"
    ds_dir = OUT / ds
    c = Counter()
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
        train_imgs = sorted(n for n in names if n.startswith("hydrovigilance/train/images/") and n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
        for idx, member in enumerate(train_imgs):
            lbl_member = member.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if lbl_member not in names:
                c["missing_label"] += 1
                continue
            raw = zf.read(member)
            h = sha256_bytes(raw)
            if h in holdout_shas:
                c["skipped_holdout"] += 1
                continue
            if h in seen_shas:
                c["skipped_duplicate"] += 1
                continue
            ylines, dropped = parse_yolo_or_poly(zf.read(lbl_member).decode("utf-8", errors="replace"), keep_classes={0, 2})
            c["dropped_conflicting_or_bad_boxes"] += dropped
            if not ylines:
                c["skipped_empty_after_conflict_drop"] += 1
                continue
            safe, ext = make_safe_name(member, idx)
            img_p, lbl_p = write_pair(ds_dir, safe, ext, raw, ylines)
            seen_shas.add(h)
            c["written"] += 1
            c["boxes"] += len(ylines)
            _record(ds, img_p, lbl_p, h, len(ylines), member, "unpacked:hydrovigilance")
    per_dataset[ds] = dict(c)

    # 5. swimmer_masks_v2 (audit-filtered, polygon -> tight bbox)
    ds = "swimmer_masks_v2"
    zp = ACQ / "swimmer_masks/mohamedemad711_swimmersegmnetationv2/v1.zip"
    sm_audit = json.loads((ACQ / "swimmer_masks/audit.json").read_text(encoding="utf-8"))
    allowed_members = [
        r["path"] for r in sm_audit.get("rows", [])
        if r.get("error") is None and not r.get("cross_split") and r.get("classes")
    ]
    ds_dir = OUT / ds
    c = Counter()
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
        for idx, member in enumerate(allowed_members):
            if member not in names:
                c["missing_member"] += 1
                continue
            lbl_member = member.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if lbl_member not in names:
                c["missing_label"] += 1
                continue
            raw = zf.read(member)
            h = sha256_bytes(raw)
            if h in holdout_shas:
                c["skipped_holdout"] += 1
                continue
            if h in seen_shas:
                c["skipped_duplicate"] += 1
                continue
            ylines, dropped = parse_yolo_or_poly(zf.read(lbl_member).decode("utf-8", errors="replace"), keep_classes=None)
            c["dropped_boxes"] += dropped
            if not ylines:
                c["skipped_empty_label"] += 1
                continue
            safe, ext = make_safe_name(member, idx)
            img_p, lbl_p = write_pair(ds_dir, safe, ext, raw, ylines)
            seen_shas.add(h)
            c["written"] += 1
            c["boxes"] += len(ylines)
            _record(ds, img_p, lbl_p, h, len(ylines), member, "unpacked:swimmer_masks_v2")
    per_dataset[ds] = dict(c)

    # 6. Create empty negative label files for the 171 buoy background images (no image copy)
    buoy_rows: list[dict] = []
    if BUOY_IMG_DIR.is_dir():
        buoy_imgs = sorted(p for p in BUOY_IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        for p in buoy_imgs:
            lbl_p = BUOY_LBL_DIR / f"{p.stem}.txt"
            lbl_p.write_text("", encoding="utf-8", newline="\n")
            buoy_rows.append({
                "path": str(p.resolve()),
                "label_path": str(lbl_p.resolve()),
                "sha256": sha256_bytes(p.read_bytes()),
                "empty_negative": True,
            })
    (BUOY_LBL_DIR / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in buoy_rows),
        encoding="utf-8",
        newline="\n",
    )

    manifest_path = OUT / "manifest.jsonl"
    manifest_text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in manifest_rows)
    manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")

    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_unpacked_images": len(manifest_rows),
        "total_boxes": sum(r["box_count"] for r in manifest_rows),
        "buoy_negative_labels_created": len(buoy_rows),
        "per_dataset": per_dataset,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
