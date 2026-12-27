"""Anti-forgetting multi-water YOLO26m continual fine-tuning with 10.8k scale-stratified
clean historical replay + R6 partial-annotation-safe drowning pack (`lr0=1e-4`, `freeze=10`).

Strictly holds out 3 unseen real drowning videos (`ud_04`, `ud_09`, `ud_12`) for zero-overlap
comparison with v7. Writes strictly under outputs/experiments/dual_v8/yolo_replay10k/.
Does NOT modify best_o2m.pt, configs/dual_v2.json, or any default weights.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from scripts.v7_finetune_yolo_drowning import (
    BASE_WEIGHT,
    CAP_PER_TRAIN_VIDEO,
    RAW_PATCH,
    SAFE_PACK,
    VAL_DROWNING_STEMS,
    YOLO_READY,
    _even_pick,
    eval_standard_splits,
    eval_unseen_drowning,
)

OUT = ROOT / "outputs/experiments/dual_v8/yolo_replay10k"

REPLAY_QUOTAS = {
    "large": 3600,           # max_box_h >= 0.25 (protects val_external & val_surface)
    "medium": 3600,          # 0.06 <= max_box_h < 0.25 (pool/river/surface bridge)
    "aerial": 3200,          # 0 < max_box_h < 0.06 (protects val_aerial)
    "empty_water_neg": 400,  # empty .txt background (waves, buoys, glare)
}


def build_scale_stratified_train_list() -> tuple[Path, dict]:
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
        if len(picked_c) + len(picked_f) < CAP_PER_TRAIN_VIDEO:
            used_c = set(picked_c)
            extra_c = [p for p in c_list if p not in used_c]
            picked_c.extend(_even_pick(extra_c, CAP_PER_TRAIN_VIDEO - len(picked_c) - len(picked_f)))
        if len(picked_c) + len(picked_f) < CAP_PER_TRAIN_VIDEO:
            used_f = set(picked_f)
            extra_f = [p for p in f_list if p not in used_f]
            picked_f.extend(_even_pick(extra_f, CAP_PER_TRAIN_VIDEO - len(picked_c) - len(picked_f)))
        drowning_paths.extend(picked_c)
        drowning_paths.extend(picked_f)
        per_vid_counts[st] = {"crops": len(picked_c), "full_masked": len(picked_f)}

    # Scan historical clean train labels once and bucket by max_box_h
    lbl_dir = YOLO_READY / "labels/train"
    img_dir = YOLO_READY / "images/train"
    img_map = {p.stem: p for p in img_dir.glob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}

    buckets: dict[str, list[Path]] = {k: [] for k in REPLAY_QUOTAS}
    for lp in sorted(lbl_dir.glob("*.txt")):
        ip = img_map.get(lp.stem)
        if ip is None:
            continue
        txt = lp.read_text(encoding="utf-8").strip()
        if not txt:
            buckets["empty_water_neg"].append(ip)
            continue
        max_h = 0.0
        for ln in txt.splitlines():
            parts = ln.split()
            if len(parts) == 5:
                try:
                    bh = float(parts[4])
                except ValueError:
                    continue
                if bh > max_h:
                    max_h = bh
        if max_h <= 0.0:
            buckets["empty_water_neg"].append(ip)
        elif max_h >= 0.25:
            buckets["large"].append(ip)
        elif max_h >= 0.06:
            buckets["medium"].append(ip)
        else:
            buckets["aerial"].append(ip)

    rng = random.Random(42)
    replay_picked: list[Path] = []
    bucket_stats: dict[str, dict[str, int]] = {}
    for bname, quota in REPLAY_QUOTAS.items():
        avail = buckets[bname]
        take = min(quota, len(avail))
        chosen = rng.sample(avail, take) if take < len(avail) else list(avail)
        replay_picked.extend(chosen)
        bucket_stats[bname] = {"available": len(avail), "sampled": take}

    all_train = drowning_paths + replay_picked
    train_txt = OUT / "train.txt"
    train_txt.write_text("\n".join(p.resolve().as_posix() for p in all_train) + "\n", encoding="utf-8", newline="\n")

    # Combined multi-scale validation list for best.pt checkpoint selection
    val_multi_paths: list[Path] = []
    for sub in ("val_surface", "val_aerial", "val_external"):
        val_multi_paths.extend(sorted((YOLO_READY / "images" / sub).glob("*.*")))
    val_multi_txt = OUT / "val_multi.txt"
    val_multi_txt.write_text("\n".join(p.resolve().as_posix() for p in val_multi_paths) + "\n", encoding="utf-8", newline="\n")

    yaml_path = OUT / "dataset_ft.yaml"
    yaml_path.write_text(
        "\n".join([
            f"train: {train_txt.resolve().as_posix()}",
            f"val: {val_multi_txt.resolve().as_posix()}",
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
        "replay_buckets": bucket_stats,
        "total_train_images": len(all_train),
        "val_multi_images": len(val_multi_paths),
        "drowning_fraction": round(len(drowning_paths) / max(len(all_train), 1), 4),
        "per_video_drowning": per_vid_counts,
    }
    return yaml_path, meta


def main() -> None:
    from ultralytics import YOLO

    t0 = time.monotonic()
    yaml_path, split_meta = build_scale_stratified_train_list()
    print("Split meta:", json.dumps(split_meta, ensure_ascii=False), flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("=== YOLO v8 Stage 1: Evaluating BASELINE (best_o2m.pt) ===", flush=True)
    base_model = YOLO(str(BASE_WEIGHT))
    before_std = eval_standard_splits(base_model)
    before_drw = eval_unseen_drowning(base_model)
    print("BEFORE std:", json.dumps(before_std), flush=True)
    print("BEFORE unseen drowning:", json.dumps(before_drw), flush=True)
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("=== YOLO v8 Stage 2: Anti-Forgetting Multi-Water FT (4 epochs, imgsz=768, AdamW lr0=1e-4, freeze=10) ===", flush=True)
    train_model = YOLO(str(BASE_WEIGHT))
    train_model.train(
        data=str(yaml_path),
        epochs=4,
        imgsz=768,
        batch=8,
        workers=2,
        device=0,
        optimizer="AdamW",
        lr0=1e-4,
        lrf=0.05,
        weight_decay=5e-4,
        warmup_epochs=0.5,
        cos_lr=True,
        freeze=10,
        amp=True,
        seed=42,
        patience=4,
        mosaic=0.5,
        close_mosaic=1,
        hsv_h=0.035,
        hsv_s=0.75,
        hsv_v=0.50,
        scale=0.5,
        translate=0.1,
        fliplr=0.5,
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

    print("=== YOLO v8 Stage 3: Evaluating FINE-TUNED (best.pt) ===", flush=True)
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

    anti_forgetting_passed = bool(
        after_std["val_external"]["map50"] >= 0.64
        and after_std["val_surface"]["map50"] >= 0.55
        and after_std["val_aerial"]["map50"] >= 0.84
        and after_drw["overall_recall_conf08_iou30"] > before_drw["overall_recall_conf08_iou30"] + 0.05
    )

    report = {
        "schema_version": "yolo_replay10k_v8",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_weights": str(BASE_WEIGHT.relative_to(ROOT).as_posix()),
        "ft_weights": str(best_ft.relative_to(ROOT).as_posix()),
        "split": split_meta,
        "hyperparams": {
            "epochs": 4,
            "imgsz": 768,
            "batch": 8,
            "optimizer": "AdamW",
            "lr0": 1e-4,
            "lrf": 0.05,
            "freeze": 10,
            "mosaic": 0.5,
            "close_mosaic": 1,
            "hsv": [0.035, 0.75, 0.50],
        },
        "before": {"standard": before_std, "unseen_drowning": before_drw},
        "after": {"standard": after_std, "unseen_drowning": after_drw},
        "deltas": deltas,
        "anti_forgetting_passed": anti_forgetting_passed,
        "runtime_seconds": round(time.monotonic() - t0, 2),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
    }
    (OUT / "yolo_ft_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"ANTI_FORGETTING_PASSED={anti_forgetting_passed}", flush=True)
    print("DELTAS:", json.dumps(deltas, indent=2), flush=True)


if __name__ == "__main__":
    main()
