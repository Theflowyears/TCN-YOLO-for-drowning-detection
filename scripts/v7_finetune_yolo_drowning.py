"""Group-isolated gentle continual fine-tuning of YOLO26m with R6 partial-annotation-safe
drowning pack + clean historical replay.

Strictly holds out 3 unseen real drowning videos (`ud_04`, `ud_09`, `ud_12`) for zero-overlap
real-drowning recall evaluation before & after fine-tuning, alongside `val_surface`, `val_aerial`,
and `val_external`.

Writes strictly under outputs/experiments/dual_v7/yolo_drowning_ft/.
Does NOT modify best_o2m.pt, configs/dual_v2.json, or any default weights.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.tracking.geometry import iou

BASE_WEIGHT = ROOT / "outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt"
SAFE_PACK = ROOT / "outputs/experiments/dual_v3/supervised_v4/round6_user/yolo_drowning_safe_pack"
RAW_PATCH = ROOT / "outputs/experiments/dual_v3/supervised_v4/round6_user/yolo_drowning_patch"
YOLO_READY = ROOT / "outputs/experiments/dual_v3/preprocessed/yolo_ready_1cls"
OUT = ROOT / "outputs/experiments/dual_v7/yolo_drowning_ft"

VAL_DROWNING_STEMS = ("ud_04", "ud_09", "ud_12")
CAP_PER_TRAIN_VIDEO = 120
REPLAY_SAMPLE_SIZE = 2400


def _read_yolo_xyxy(lbl_path: Path) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    if not lbl_path.is_file():
        return boxes
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = map(float, parts)
        boxes.append((
            max(0.0, min(1.0, cx - bw * 0.5)),
            max(0.0, min(1.0, cy - bh * 0.5)),
            max(0.0, min(1.0, cx + bw * 0.5)),
            max(0.0, min(1.0, cy + bh * 0.5)),
        ))
    return boxes


def _even_pick(items: list[Path], k: int) -> list[Path]:
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    idxs = sorted({int(round(p)) for p in np.linspace(0, len(items) - 1, k)})
    if len(idxs) < k:
        seen = set(idxs)
        for i in range(len(items)):
            if i not in seen:
                idxs.append(i)
                seen.add(i)
                if len(idxs) == k:
                    break
        idxs.sort()
    return [items[i] for i in idxs]


def build_train_list() -> tuple[Path, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    by_vid_crops: dict[str, list[Path]] = defaultdict(list)
    by_vid_full: dict[str, list[Path]] = defaultdict(list)

    for p in sorted((SAFE_PACK / "crops/images").glob("*.jpg")):
        stem = "_".join(p.stem.split("_")[:2])
        if stem in VAL_DROWNING_STEMS:
            continue
        if (SAFE_PACK / "crops/labels" / f"{p.stem}.txt").is_file():
            by_vid_crops[stem].append(p)

    for p in sorted((SAFE_PACK / "full_masked/images").glob("*.jpg")):
        stem = "_".join(p.stem.split("_")[:2])
        if stem in VAL_DROWNING_STEMS:
            continue
        if (SAFE_PACK / "full_masked/labels" / f"{p.stem}.txt").is_file():
            by_vid_full[stem].append(p)

    train_stems = sorted(set(by_vid_crops.keys()) | set(by_vid_full.keys()))
    assert set(train_stems).isdisjoint(VAL_DROWNING_STEMS)

    drowning_paths: list[Path] = []
    per_vid_counts: dict[str, dict[str, int]] = {}
    for st in train_stems:
        c_list = by_vid_crops[st]
        f_list = by_vid_full[st]
        c_target = int(round(CAP_PER_TRAIN_VIDEO * 0.70))
        f_target = CAP_PER_TRAIN_VIDEO - c_target
        picked_c = _even_pick(c_list, c_target)
        picked_f = _even_pick(f_list, f_target)
        # Top up if one bucket had fewer than target
        if len(picked_c) + len(picked_f) < CAP_PER_TRAIN_VIDEO:
            used_c = set(picked_c)
            extra_c = [p for p in c_list if p not in used_c]
            need = CAP_PER_TRAIN_VIDEO - len(picked_c) - len(picked_f)
            picked_c.extend(_even_pick(extra_c, need))
        if len(picked_c) + len(picked_f) < CAP_PER_TRAIN_VIDEO:
            used_f = set(picked_f)
            extra_f = [p for p in f_list if p not in used_f]
            need = CAP_PER_TRAIN_VIDEO - len(picked_c) - len(picked_f)
            picked_f.extend(_even_pick(extra_f, need))
        drowning_paths.extend(picked_c)
        drowning_paths.extend(picked_f)
        per_vid_counts[st] = {"crops": len(picked_c), "full_masked": len(picked_f)}

    # Historical clean replay (zero duplication via path list)
    all_replay = [
        p for p in sorted((YOLO_READY / "images/train").glob("*.*"))
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        and (YOLO_READY / "labels/train" / f"{p.stem}.txt").is_file()
    ]
    rng = random.Random(42)
    replay_picked = rng.sample(all_replay, min(REPLAY_SAMPLE_SIZE, len(all_replay)))
    all_train = drowning_paths + replay_picked

    train_txt = OUT / "train.txt"
    train_txt.write_text("\n".join(p.resolve().as_posix() for p in all_train) + "\n", encoding="utf-8", newline="\n")

    yaml_path = OUT / "dataset_ft.yaml"
    yaml_path.write_text(
        "\n".join([
            f"train: {train_txt.resolve().as_posix()}",
            f"val: {(YOLO_READY / 'images/val_surface').resolve().as_posix()}",
            "nc: 1",
            "names:",
            "  0: person",
            "",
        ]),
        encoding="utf-8",
        newline="\n",
    )

    meta = {
        "train_drowning_stems": train_stems,
        "val_drowning_stems": list(VAL_DROWNING_STEMS),
        "drowning_images": len(drowning_paths),
        "replay_images": len(replay_picked),
        "total_train_images": len(all_train),
        "drowning_fraction": round(len(drowning_paths) / max(len(all_train), 1), 4),
        "per_video_drowning": per_vid_counts,
    }
    return yaml_path, meta


def eval_standard_splits(model) -> dict:
    out = {}
    for name, yaml_name in (
        ("val_surface", "dataset_surface_val.yaml"),
        ("val_aerial", "dataset_aerial_val.yaml"),
        ("val_external", "dataset_external_val.yaml"),
    ):
        res = model.val(
            data=str(YOLO_READY / yaml_name),
            imgsz=768,
            batch=8,
            workers=2,
            device=0,
            plots=False,
            verbose=False,
        )
        out[name] = {
            "precision": round(float(res.box.mp), 4),
            "recall": round(float(res.box.mr), 4),
            "map50": round(float(res.box.map50), 4),
            "map50_95": round(float(res.box.map), 4),
        }
    return out


def eval_unseen_drowning(model) -> dict:
    img_dir = RAW_PATCH / "images"
    lbl_dir = RAW_PATCH / "labels"
    per_vid: dict[str, dict] = {}
    tot_gt = h20_30 = h20_50 = h08_30 = h08_50 = 0

    for stem in VAL_DROWNING_STEMS:
        imgs = sorted(img_dir.glob(f"{stem}_*.jpg"))
        v_gt = v20_30 = v20_50 = v08_30 = v08_50 = 0
        for s in range(0, len(imgs), 16):
            chunk = imgs[s : s + 16]
            preds = model.predict([str(p) for p in chunk], imgsz=1280, classes=[0], conf=0.08, device=0, verbose=False)
            for p, pr in zip(chunk, preds, strict=True):
                gts = _read_yolo_xyxy(lbl_dir / f"{p.stem}.txt")
                if not gts:
                    continue
                p_boxes = pr.boxes.xyxyn.tolist() if pr.boxes is not None and len(pr.boxes) > 0 else []
                p_confs = pr.boxes.conf.tolist() if pr.boxes is not None and len(pr.boxes) > 0 else []
                p20 = [tuple(b) for b, c in zip(p_boxes, p_confs) if c >= 0.20]
                p08 = [tuple(b) for b, c in zip(p_boxes, p_confs) if c >= 0.08]
                for gb in gts:
                    v_gt += 1
                    b20 = max((iou(gb, pb) for pb in p20), default=0.0)
                    b08 = max((iou(gb, pb) for pb in p08), default=0.0)
                    if b20 >= 0.30:
                        v20_30 += 1
                    if b20 >= 0.50:
                        v20_50 += 1
                    if b08 >= 0.30:
                        v08_30 += 1
                    if b08 >= 0.50:
                        v08_50 += 1
        tot_gt += v_gt
        h20_30 += v20_30
        h20_50 += v20_50
        h08_30 += v08_30
        h08_50 += v08_50
        per_vid[stem] = {
            "images": len(imgs),
            "gt_boxes": v_gt,
            "recall_conf20_iou30": round(v20_30 / max(v_gt, 1), 4),
            "recall_conf20_iou50": round(v20_50 / max(v_gt, 1), 4),
            "recall_conf08_iou30": round(v08_30 / max(v_gt, 1), 4),
            "recall_conf08_iou50": round(v08_50 / max(v_gt, 1), 4),
        }

    return {
        "total_gt_boxes": tot_gt,
        "overall_recall_conf20_iou30": round(h20_30 / max(tot_gt, 1), 4),
        "overall_recall_conf20_iou50": round(h20_50 / max(tot_gt, 1), 4),
        "overall_recall_conf08_iou30": round(h08_30 / max(tot_gt, 1), 4),
        "overall_recall_conf08_iou50": round(h08_50 / max(tot_gt, 1), 4),
        "per_video": per_vid,
    }


def main() -> None:
    from ultralytics import YOLO

    t0 = time.monotonic()
    yaml_path, split_meta = build_train_list()
    print("Split meta:", json.dumps(split_meta, ensure_ascii=False), flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("=== YOLO FT Stage 1: Evaluating BASELINE (best_o2m.pt) ===", flush=True)
    base_model = YOLO(str(BASE_WEIGHT))
    before_std = eval_standard_splits(base_model)
    before_drw = eval_unseen_drowning(base_model)
    print("BEFORE std:", json.dumps(before_std), flush=True)
    print("BEFORE unseen drowning:", json.dumps(before_drw), flush=True)
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("=== YOLO FT Stage 2: Gentle Continual Fine-Tuning (5 epochs, AdamW lr0=2e-4) ===", flush=True)
    train_model = YOLO(str(BASE_WEIGHT))
    train_model.train(
        data=str(yaml_path),
        epochs=5,
        imgsz=640,
        batch=8,
        workers=2,
        device=0,
        optimizer="AdamW",
        lr0=2e-4,
        lrf=0.05,
        weight_decay=5e-4,
        warmup_epochs=0.5,
        cos_lr=True,
        amp=True,
        seed=42,
        patience=5,
        plots=False,
        project=str(OUT),
        name="run",
        exist_ok=True,
    )
    del train_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_ft = OUT / "run/weights/best.pt"
    if not best_ft.is_file():
        raise RuntimeError(f"Expected fine-tuned checkpoint missing: {best_ft}")

    print("=== YOLO FT Stage 3: Evaluating FINE-TUNED (best.pt) ===", flush=True)
    ft_model = YOLO(str(best_ft))
    after_std = eval_standard_splits(ft_model)
    after_drw = eval_unseen_drowning(ft_model)
    print("AFTER std:", json.dumps(after_std), flush=True)
    print("AFTER unseen drowning:", json.dumps(after_drw), flush=True)

    deltas = {
        "unseen_drowning_conf20_iou30": round(after_drw["overall_recall_conf20_iou30"] - before_drw["overall_recall_conf20_iou30"], 4),
        "unseen_drowning_conf20_iou50": round(after_drw["overall_recall_conf20_iou50"] - before_drw["overall_recall_conf20_iou50"], 4),
        "unseen_drowning_conf08_iou30": round(after_drw["overall_recall_conf08_iou30"] - before_drw["overall_recall_conf08_iou30"], 4),
        "unseen_drowning_conf08_iou50": round(after_drw["overall_recall_conf08_iou50"] - before_drw["overall_recall_conf08_iou50"], 4),
        "val_surface_map50": round(after_std["val_surface"]["map50"] - before_std["val_surface"]["map50"], 4),
        "val_aerial_map50": round(after_std["val_aerial"]["map50"] - before_std["val_aerial"]["map50"], 4),
        "val_external_map50": round(after_std["val_external"]["map50"] - before_std["val_external"]["map50"], 4),
    }

    report = {
        "schema_version": "yolo_drowning_ft_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_weights": str(BASE_WEIGHT.relative_to(ROOT).as_posix()),
        "ft_weights": str(best_ft.relative_to(ROOT).as_posix()),
        "split": split_meta,
        "before": {"standard": before_std, "unseen_drowning": before_drw},
        "after": {"standard": after_std, "unseen_drowning": after_drw},
        "deltas": deltas,
        "runtime_seconds": round(time.monotonic() - t0, 2),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
    }
    (OUT / "yolo_ft_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("DELTAS:", json.dumps(deltas, indent=2), flush=True)


if __name__ == "__main__":
    main()
