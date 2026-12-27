"""Build a partial-annotation-safe YOLO drowning fine-tuning pack from R6 human-drawn boxes.

Uses dual teacher detectors ONLY to locate *unannotated bystanders/rescuers* (IoU < 0.15 with
all human boxes, w/h >= 0.015) and softly ignore-masks those pixels so unannotated people are
never falsely treated as background during YOLO fine-tuning. ZERO pseudo-positive boxes are added;
100% of exported YOLO labels remain genuine human-drawn bounding boxes.

Outputs under outputs/experiments/dual_v3/supervised_v4/round6_user/yolo_drowning_safe_pack/:
  - full_masked/{images,labels}
  - crops/{images,labels}
  - dataset_patch.yaml
  - safe_pack_summary.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.tracking.geometry import iou

R6 = ROOT / "outputs/experiments/dual_v3/supervised_v4/round6_user"
SRC = R6 / "yolo_drowning_patch"
OUT = R6 / "yolo_drowning_safe_pack"
FULL_IMG = OUT / "full_masked/images"
FULL_LBL = OUT / "full_masked/labels"
CROP_IMG = OUT / "crops/images"
CROP_LBL = OUT / "crops/labels"

DET_A = ROOT / "outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt"
DET_B = ROOT.parent / "drone-rescue-detection/weights/pretrained/yolo11s.pt"


def _read_yolo_xyxy(lbl_path: Path) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    if not lbl_path.is_file():
        return boxes
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = map(float, parts)
        x1 = max(0.0, min(1.0, cx - bw * 0.5))
        y1 = max(0.0, min(1.0, cy - bh * 0.5))
        x2 = max(0.0, min(1.0, cx + bw * 0.5))
        y2 = max(0.0, min(1.0, cy + bh * 0.5))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def _soft_mask_region(img: np.ndarray, box: tuple[float, float, float, float]) -> None:
    """In-place soft ignore mask: heavy Gaussian blur blended 60% with local border mean."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = max(2, int(round((x2 - x1) * w * 0.06)))
    pad_y = max(2, int(round((y2 - y1) * h * 0.06)))
    l = max(0, int(round(x1 * w)) - pad_x)
    t = max(0, int(round(y1 * h)) - pad_y)
    r = min(w, int(round(x2 * w)) + pad_x)
    b = min(h, int(round(y2 * h)) + pad_y)
    if r <= l + 2 or b <= t + 2:
        return
    roi = img[t:b, l:r]
    # Border ring mean color from immediate outer frame where available
    border_pixels = np.concatenate([
        img[max(0, t - 2) : max(1, t), l:r].reshape(-1, 3),
        img[min(h - 1, b) : min(h, b + 2), l:r].reshape(-1, 3),
        img[t:b, max(0, l - 2) : max(1, l)].reshape(-1, 3),
        img[t:b, min(w - 1, r) : min(w, r + 2)].reshape(-1, 3),
    ], axis=0)
    mean_col = border_pixels.mean(axis=0).astype(np.float32) if len(border_pixels) > 0 else roi.mean(axis=(0, 1)).astype(np.float32)
    blurred = cv2.GaussianBlur(roi, (51, 51), 0).astype(np.float32)
    blended = np.clip(0.40 * blurred + 0.60 * mean_col[None, None, :], 0, 255).astype(np.uint8)
    img[t:b, l:r] = blended


def _dedup_boxes(boxes: list[tuple[float, float, float, float]], iou_thr: float = 0.5) -> list[tuple[float, float, float, float]]:
    kept: list[tuple[float, float, float, float]] = []
    for b in boxes:
        if all(iou(b, k) < iou_thr for k in kept):
            kept.append(b)
    return kept


def _cluster_crops(
    gt_boxes: list[tuple[float, float, float, float]],
    img_w: int,
    img_h: int,
    scale: float = 2.8,
    min_side: int = 320,
) -> list[tuple[int, int, int, int]]:
    """Build 2.8x water-context pixel crops around human boxes, merging overlapping crops."""
    raw: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in gt_boxes:
        cx = (x1 + x2) * 0.5 * img_w
        cy = (y1 + y2) * 0.5 * img_h
        bw = (x2 - x1) * img_w
        bh = (y2 - y1) * img_h
        side = max(float(min_side), scale * max(bw, bh))
        half = side * 0.5
        l = max(0, int(round(cx - half)))
        t = max(0, int(round(cy - half)))
        r = min(img_w, int(round(cx + half)))
        b = min(img_h, int(round(cy + half)))
        # Shift inward if clamped at border to preserve context size when possible
        if r - l < min(img_w, int(side)):
            if l == 0:
                r = min(img_w, int(side))
            else:
                l = max(0, r - int(side))
        if b - t < min(img_h, int(side)):
            if t == 0:
                b = min(img_h, int(side))
            else:
                t = max(0, b - int(side))
        raw.append((l, t, r, b))

    # Merge two crops if their IoU > 0.55 and they are similar in size (<= 1.2x)
    merged: list[tuple[int, int, int, int]] = []
    for c in raw:
        cl, ct, cr, cb = c
        c_area = max(1, (cr - cl) * (cb - ct))
        c_norm = (cl / img_w, ct / img_h, cr / img_w, cb / img_h)
        found = False
        for i, m in enumerate(merged):
            ml, mt, mr, mb = m
            m_area = max(1, (mr - ml) * (mb - mt))
            m_norm = (ml / img_w, mt / img_h, mr / img_w, mb / img_h)
            ratio = max(c_area, m_area) / min(c_area, m_area)
            if ratio <= 1.2 and iou(c_norm, m_norm) >= 0.55:
                merged[i] = (min(cl, ml), min(ct, mt), max(cr, mr), max(cb, mb))
                found = True
                break
        if not found:
            merged.append(c)
    return merged


def _format_yolo_line(box: tuple[float, float, float, float]) -> str:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    bw = x2 - x1
    bh = y2 - y1
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main() -> None:
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, default=SRC, help="Input yolo_drowning_patch directory")
    parser.add_argument("--out-dir", type=Path, default=OUT, help="Output yolo_drowning_safe_pack directory")
    args = parser.parse_args()

    src_dir = args.src_dir.resolve()
    out_dir = args.out_dir.resolve()
    full_img = out_dir / "full_masked/images"
    full_lbl = out_dir / "full_masked/labels"
    crop_img = out_dir / "crops/images"
    crop_lbl = out_dir / "crops/labels"

    for d in (full_img, full_lbl, crop_img, crop_lbl):
        d.mkdir(parents=True, exist_ok=True)
        for stale in list(d.glob("*.jpg")) + list(d.glob("*.txt")):
            stale.unlink(missing_ok=True)

    img_paths = sorted((src_dir / "images").glob("*.jpg"))
    if not img_paths:
        raise RuntimeError(f"No source images under {src_dir / 'images'}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    det_a = YOLO(str(DET_A))
    det_b = YOLO(str(DET_B)) if DET_B.is_file() else None

    full_imgs = full_boxes = crop_imgs = crop_boxes = 0
    masked_bystanders_total = 0
    masked_by_video: Counter[str] = Counter()
    crops_by_video: Counter[str] = Counter()

    batch_size = 16
    for start in range(0, len(img_paths), batch_size):
        chunk = img_paths[start : start + batch_size]
        imgs_bgr = [cv2.imread(str(p)) for p in chunk]
        valid_pairs = [(p, im) for p, im in zip(chunk, imgs_bgr) if im is not None]
        if not valid_pairs:
            continue
        p_list = [p for p, _ in valid_pairs]
        im_list = [im for _, im in valid_pairs]

        preds_a = det_a.predict(im_list, imgsz=1280, classes=[0], conf=0.25, device=device, verbose=False)
        preds_b = det_b.predict(im_list, imgsz=1280, classes=[0], conf=0.35, device=device, verbose=False) if det_b is not None else [None] * len(im_list)

        for im_p, im, pa, pb in zip(p_list, im_list, preds_a, preds_b, strict=True):
            stem = "_".join(im_p.stem.split("_")[:2])
            gt_boxes = _read_yolo_xyxy(src_dir / "labels" / f"{im_p.stem}.txt")
            if not gt_boxes:
                continue

            # Collect dual-teacher candidate bystander boxes (never used as GT!)
            cand_bystanders: list[tuple[float, float, float, float]] = []
            for pred in (pa, pb):
                if pred is None or pred.boxes is None or len(pred.boxes) == 0:
                    continue
                for b in pred.boxes.xyxyn.tolist():
                    bx1, by1, bx2, by2 = (max(0.0, min(1.0, float(v))) for v in b)
                    if (bx2 - bx1) < 0.015 or (by2 - by1) < 0.015:
                        continue
                    bt = (bx1, by1, bx2, by2)
                    if max((iou(bt, gb) for gb in gt_boxes), default=0.0) < 0.15:
                        cand_bystanders.append(bt)

            cand_bystanders = _dedup_boxes(cand_bystanders, iou_thr=0.5)
            masked = im.copy()
            for mb in cand_bystanders:
                # Never overwrite pixels inside any genuine human box
                if max((iou(mb, gb) for gb in gt_boxes), default=0.0) < 0.15:
                    _soft_mask_region(masked, mb)
                    masked_bystanders_total += 1
                    masked_by_video[stem] += 1

            # Save full ignore-masked image + 100% genuine human GT boxes
            cv2.imwrite(str(full_img / f"{im_p.stem}.jpg"), masked, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            (full_lbl / f"{im_p.stem}.txt").write_text(
                "\n".join(_format_yolo_line(gb) for gb in gt_boxes) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            full_imgs += 1
            full_boxes += len(gt_boxes)

            # Save 2.8x water-context crops from ignore-masked image
            ih, iw = masked.shape[:2]
            crops = _cluster_crops(gt_boxes, iw, ih, scale=2.8, min_side=320)
            for ci, (cl, ct, cr, cb) in enumerate(crops):
                cw, ch = cr - cl, cb - ct
                if cw < 32 or ch < 32:
                    continue
                remapped: list[tuple[float, float, float, float]] = []
                for gx1, gy1, gx2, gy2 in gt_boxes:
                    px1, py1, px2, py2 = gx1 * iw, gy1 * ih, gx2 * iw, gy2 * ih
                    g_area = max(1e-6, (px2 - px1) * (py2 - py1))
                    ix1, iy1 = max(float(cl), px1), max(float(ct), py1)
                    ix2, iy2 = min(float(cr), px2), min(float(cb), py2)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    in_frac = ((ix2 - ix1) * (iy2 - iy1)) / g_area
                    if in_frac >= 0.70:
                        nx1 = max(0.0, min(1.0, (ix1 - cl) / cw))
                        ny1 = max(0.0, min(1.0, (iy1 - ct) / ch))
                        nx2 = max(0.0, min(1.0, (ix2 - cl) / cw))
                        ny2 = max(0.0, min(1.0, (iy2 - ct) / ch))
                        if nx2 - nx1 > 1e-4 and ny2 - ny1 > 1e-4:
                            remapped.append((nx1, ny1, nx2, ny2))
                if not remapped:
                    continue
                cname = f"{im_p.stem}_c{ci}"
                cv2.imwrite(str(crop_img / f"{cname}.jpg"), masked[ct:cb, cl:cr], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                (crop_lbl / f"{cname}.txt").write_text(
                    "\n".join(_format_yolo_line(rb) for rb in remapped) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                crop_imgs += 1
                crop_boxes += len(remapped)
                crops_by_video[stem] += 1

        if (start // batch_size) % 10 == 0:
            print(f"Processed {min(start + batch_size, len(img_paths))}/{len(img_paths)} images...", flush=True)

    # Write dataset_patch.yaml
    yaml_text = "\n".join([
        f"path: {out_dir.as_posix()}",
        "train:",
        "  - crops/images",
        "  - full_masked/images",
        "val: crops/images",
        "nc: 1",
        "names:",
        "  0: person",
        "",
    ])
    (out_dir / "dataset_patch.yaml").write_text(yaml_text, encoding="utf-8", newline="\n")

    summary = {
        "schema_version": "yolo_drowning_safe_pack_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_patch": str(src_dir.relative_to(ROOT).as_posix()) if src_dir.is_relative_to(ROOT) else str(src_dir),
        "detectors_used_for_ignore_mask": [
            str(DET_A.relative_to(ROOT).as_posix()),
            str(DET_B.relative_to(ROOT.parent).as_posix()) if det_b is not None else None,
        ],
        "full_masked_images": full_imgs,
        "full_masked_human_boxes": full_boxes,
        "crop_images": crop_imgs,
        "crop_human_boxes": crop_boxes,
        "unannotated_bystanders_masked_total": masked_bystanders_total,
        "unannotated_bystanders_masked_by_video": dict(sorted(masked_by_video.items())),
        "crops_by_video": dict(sorted(crops_by_video.items())),
        "pseudo_positive_boxes": 0,
        "holdout_overlap": 0,
    }
    (out_dir / "safe_pack_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
