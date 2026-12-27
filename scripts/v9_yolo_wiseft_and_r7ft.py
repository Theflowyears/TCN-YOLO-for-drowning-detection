"""YOLO26m WiSE-FT Weight-Space Soup + Combined R6 & R7 Safe-Pack Continual Fine-Tuning.

Phases:
  1. Instant WiSE-FT soup: best_o2m.pt x dual_v7/yolo_drowning_ft/run/weights/best.pt
     alpha in {0.0, 0.25, 0.35, 0.50, 1.0}
  2. Combined R6+R7 safe-pack continual fine-tune (excluding holdouts: R6 ud_04/09/12 & R7 ub7_07/08)
     with 6,000 scale-stratified historical replay, explicit AdamW, lr0=1.2e-4, freeze=0, epochs=4, imgsz=768
  3. Post-FT WiSE-FT soup: best_o2m.pt x run_r6r7/weights/best.pt
     alpha in {0.35, 0.50, 0.65, 1.0}

Selects the Pareto-best model maximizing unseen R6+R7 recall while bounding val_external drop <= 5 pp
and val_aerial drop <= 2 pp (or falls back to best constrained tradeoff clearly reported).
Writes strictly under outputs/experiments/dual_v9/yolo_upgrade/.
Does NOT modify best_o2m.pt, configs/dual_v2.json, or any default weights.
"""
from __future__ import annotations

from collections import defaultdict
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.tracking.geometry import iou
from scripts.v7_finetune_yolo_drowning import (
    BASE_WEIGHT,
    RAW_PATCH as R6_RAW_PATCH,
    SAFE_PACK as R6_SAFE_PACK,
    VAL_DROWNING_STEMS as R6_VAL_STEMS,
    YOLO_READY,
    _even_pick,
    _read_yolo_xyxy,
    eval_standard_splits,
    eval_unseen_drowning,
)

V7_WEIGHT = ROOT / "outputs/experiments/dual_v7/yolo_drowning_ft/run/weights/best.pt"
R7_SAFE_PACK = ROOT / "outputs/experiments/dual_v3/supervised_v4/round7_user/yolo_drowning_safe_pack"
R7_RAW_PATCH = ROOT / "outputs/experiments/dual_v3/supervised_v4/round7_user/yolo_drowning_patch"
R7_VAL_STEMS = ("ub7_07", "ub7_08")
OUT = ROOT / "outputs/experiments/dual_v9/yolo_upgrade"

CAP_PER_TRAIN_VIDEO = 140
REPLAY_QUOTAS = {
    "large": 2000,
    "medium": 2000,
    "aerial": 1800,
    "empty_water_neg": 200,
}


def build_wiseft_checkpoint(base_path: Path, ft_path: Path, alpha: float, out_path: Path) -> Path:
    """Linearly interpolate floating-point weights/buffers between two identical Ultralytics checkpoints."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
    ft_ckpt = torch.load(ft_path, map_location="cpu", weights_only=False)

    soup_ckpt = copy.deepcopy(base_ckpt)
    b_model = base_ckpt["model"]
    f_model = ft_ckpt["model"]
    b_sd = b_model.state_dict()
    f_sd = f_model.state_dict()

    only_in_base = sorted(set(b_sd.keys()) - set(f_sd.keys()))
    only_in_ft = sorted(set(f_sd.keys()) - set(b_sd.keys()))
    if only_in_ft or any("one2one" not in k for k in only_in_base):
        raise RuntimeError(
            f"Unexpected state dict keys mismatch between {base_path} and {ft_path}: "
            f"only_in_ft={only_in_ft[:5]}, non_one2one_base={[k for k in only_in_base if 'one2one' not in k][:5]}"
        )

    merged_sd = {}
    for k, bv in b_sd.items():
        if k in f_sd:
            fv = f_sd[k]
            if bv.is_floating_point() and fv.is_floating_point() and bv.shape == fv.shape:
                merged_sd[k] = ((1.0 - alpha) * bv.float() + alpha * fv.float()).to(dtype=bv.dtype)
            else:
                merged_sd[k] = bv.clone()
        else:
            # Unused auxiliary one2one branch retained from base_o2m
            merged_sd[k] = bv.clone()
    soup_ckpt["model"].load_state_dict(merged_sd, strict=True)
    soup_ckpt["ema"] = None
    torch.save(soup_ckpt, out_path)
    return out_path


def eval_r7_holdout(model) -> dict:
    img_dir = R7_RAW_PATCH / "images"
    lbl_dir = R7_RAW_PATCH / "labels"
    per_vid: dict[str, dict] = {}
    tot_gt = h20_30 = h20_50 = h08_30 = h08_50 = 0

    for stem in R7_VAL_STEMS:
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


def _collect_safe_pack(pack_dir: Path, exclude_stems: tuple[str, ...]) -> tuple[list[Path], dict[str, dict[str, int]]]:
    by_vid_crops: dict[str, list[Path]] = defaultdict(list)
    by_vid_full: dict[str, list[Path]] = defaultdict(list)
    for p in sorted((pack_dir / "crops/images").glob("*.jpg")):
        stem = "_".join(p.stem.split("_")[:2])
        if stem in exclude_stems:
            continue
        if (pack_dir / "crops/labels" / f"{p.stem}.txt").is_file():
            by_vid_crops[stem].append(p)
    for p in sorted((pack_dir / "full_masked/images").glob("*.jpg")):
        stem = "_".join(p.stem.split("_")[:2])
        if stem in exclude_stems:
            continue
        if (pack_dir / "full_masked/labels" / f"{p.stem}.txt").is_file():
            by_vid_full[stem].append(p)

    train_stems = sorted(set(by_vid_crops) | set(by_vid_full))
    assert set(train_stems).isdisjoint(exclude_stems)

    paths: list[Path] = []
    counts: dict[str, dict[str, int]] = {}
    for st in train_stems:
        c_list = by_vid_crops[st]
        f_list = by_vid_full[st]
        c_target = int(round(CAP_PER_TRAIN_VIDEO * 0.70))
        f_target = CAP_PER_TRAIN_VIDEO - c_target
        picked_c = _even_pick(c_list, c_target)
        picked_f = _even_pick(f_list, f_target)
        if len(picked_c) + len(picked_f) < CAP_PER_TRAIN_VIDEO:
            used_c = set(picked_c)
            picked_c.extend(_even_pick([p for p in c_list if p not in used_c], CAP_PER_TRAIN_VIDEO - len(picked_c) - len(picked_f)))
        if len(picked_c) + len(picked_f) < CAP_PER_TRAIN_VIDEO:
            used_f = set(picked_f)
            picked_f.extend(_even_pick([p for p in f_list if p not in used_f], CAP_PER_TRAIN_VIDEO - len(picked_c) - len(picked_f)))
        paths.extend(picked_c)
        paths.extend(picked_f)
        counts[st] = {"crops": len(picked_c), "full_masked": len(picked_f)}
    return paths, counts


def build_combined_train_list() -> tuple[Path, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    r6_paths, r6_cnt = _collect_safe_pack(R6_SAFE_PACK, R6_VAL_STEMS)
    r7_paths, r7_cnt = _collect_safe_pack(R7_SAFE_PACK, R7_VAL_STEMS)
    new_paths = r6_paths + r7_paths

    # Scale-stratified clean historical replay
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
                    max_h = max(max_h, float(parts[4]))
                except ValueError:
                    continue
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
    bucket_stats = {}
    for bname, quota in REPLAY_QUOTAS.items():
        avail = buckets[bname]
        take = min(quota, len(avail))
        replay_picked.extend(rng.sample(avail, take) if take < len(avail) else list(avail))
        bucket_stats[bname] = {"available": len(avail), "sampled": take}

    all_train = new_paths + replay_picked
    train_txt = OUT / "train_r6r7.txt"
    train_txt.write_text("\n".join(p.resolve().as_posix() for p in all_train) + "\n", encoding="utf-8", newline="\n")

    val_multi_paths: list[Path] = []
    for sub in ("val_surface", "val_aerial", "val_external"):
        val_multi_paths.extend(sorted((YOLO_READY / "images" / sub).glob("*.*")))
    val_multi_txt = OUT / "val_multi.txt"
    val_multi_txt.write_text("\n".join(p.resolve().as_posix() for p in val_multi_paths) + "\n", encoding="utf-8", newline="\n")

    yaml_path = OUT / "dataset_ft_r6r7.yaml"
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
        "r6_train_stems": sorted(r6_cnt),
        "r6_holdout_stems": list(R6_VAL_STEMS),
        "r7_train_stems": sorted(r7_cnt),
        "r7_holdout_stems": list(R7_VAL_STEMS),
        "r6_images": len(r6_paths),
        "r7_images": len(r7_paths),
        "replay_images": len(replay_picked),
        "replay_buckets": bucket_stats,
        "total_train_images": len(all_train),
        "new_domain_fraction": round(len(new_paths) / max(len(all_train), 1), 4),
    }
    return yaml_path, meta


def eval_candidate(tag: str, weight_path: Path) -> dict:
    from ultralytics import YOLO

    m = YOLO(str(weight_path))
    std = eval_standard_splits(m)
    r6_u = eval_unseen_drowning(m)
    r7_u = eval_r7_holdout(m)
    r6_r = r6_u["overall_recall_conf08_iou30"]
    r7_r = r7_u["overall_recall_conf08_iou30"]
    print(
        f"  [{tag:20s}] surf={std['val_surface']['map50']:.4f} aer={std['val_aerial']['map50']:.4f} "
        f"ext={std['val_external']['map50']:.4f} | R6_u(c08/30)={r6_r:.4f} R7_u(c08/30)={r7_r:.4f} "
        f"R6_u(c20/30)={r6_u['overall_recall_conf20_iou30']:.4f} R7_u(c20/30)={r7_u['overall_recall_conf20_iou30']:.4f}",
        flush=True,
    )
    return {
        "weights": str(weight_path.relative_to(ROOT).as_posix()),
        "standard": std,
        "unseen_r6": r6_u,
        "unseen_r7": r7_u,
    }


def main() -> None:
    from ultralytics import YOLO

    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    soups_dir = OUT / "soups"
    soups_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}

    print("=== Phase 1: Instant WiSE-FT Soup (best_o2m x v7_drowning_ft) ===", flush=True)
    results["base_o2m"] = eval_candidate("base_o2m", BASE_WEIGHT)
    for alpha in (0.25, 0.35, 0.50, 1.0):
        tag = f"v7_wiseft_a{int(round(alpha*100)):03d}"
        if alpha == 1.0:
            wp = V7_WEIGHT
        else:
            wp = build_wiseft_checkpoint(BASE_WEIGHT, V7_WEIGHT, alpha, soups_dir / f"{tag}.pt")
        results[tag] = eval_candidate(tag, wp)

    print("\n=== Phase 2: Combined R6+R7 Safe-Pack Continual Fine-Tune ===", flush=True)
    yaml_path, split_meta = build_combined_train_list()
    print("Split meta:", json.dumps(split_meta, ensure_ascii=False), flush=True)
    det = YOLO(str(BASE_WEIGHT))
    det.train(
        data=str(yaml_path),
        epochs=4,
        imgsz=768,
        batch=8,
        workers=4,
        device=0,
        optimizer="AdamW",
        lr0=1.2e-4,
        lrf=0.1,
        freeze=0,
        mosaic=0.5,
        hsv_h=0.03,
        hsv_s=0.70,
        hsv_v=0.45,
        project=str(OUT),
        name="run_r6r7",
        exist_ok=True,
        plots=False,
        verbose=False,
        seed=42,
    )
    ft_weight = OUT / "run_r6r7/weights/best.pt"
    if not ft_weight.is_file():
        raise RuntimeError(f"Training did not produce {ft_weight}")

    print("\n=== Phase 3: Post-FT WiSE-FT Soup (best_o2m x v9_r6r7_ft) ===", flush=True)
    for alpha in (0.35, 0.50, 0.65, 1.0):
        tag = f"v9_r6r7_a{int(round(alpha*100)):03d}"
        if alpha == 1.0:
            wp = ft_weight
        else:
            wp = build_wiseft_checkpoint(BASE_WEIGHT, ft_weight, alpha, soups_dir / f"{tag}.pt")
        results[tag] = eval_candidate(tag, wp)

    # Pareto selection: maximize unseen R6+R7 c0.08/IoU>=0.30 mean recall subject to bounded forgetting
    base_ext = results["base_o2m"]["standard"]["val_external"]["map50"]
    base_aer = results["base_o2m"]["standard"]["val_aerial"]["map50"]

    def _score_cand(tag: str) -> tuple[bool, float]:
        r = results[tag]
        ext_ok = (base_ext - r["standard"]["val_external"]["map50"]) <= 0.05
        aer_ok = (base_aer - r["standard"]["val_aerial"]["map50"]) <= 0.02
        mean_unseen = 0.5 * (
            r["unseen_r6"]["overall_recall_conf08_iou30"] + r["unseen_r7"]["overall_recall_conf08_iou30"]
        )
        return (ext_ok and aer_ok, mean_unseen)

    feasible = [k for k in results if k != "base_o2m" and _score_cand(k)[0]]
    if feasible:
        best_tag = max(feasible, key=lambda k: _score_cand(k)[1])
        constraints_met = True
    else:
        # Pick highest mean unseen recall minus penalty for excess forgetting
        def _penalized(k: str) -> float:
            r = results[k]
            mu = 0.5 * (r["unseen_r6"]["overall_recall_conf08_iou30"] + r["unseen_r7"]["overall_recall_conf08_iou30"])
            d_ext = max(0.0, base_ext - r["standard"]["val_external"]["map50"] - 0.05)
            d_aer = max(0.0, base_aer - r["standard"]["val_aerial"]["map50"] - 0.02)
            return mu - 2.0 * (d_ext + d_aer)
        best_tag = max([k for k in results if k != "base_o2m"], key=_penalized)
        constraints_met = False

    best_src = ROOT / results[best_tag]["weights"]
    best_dst = OUT / "best_wiseft.pt"
    if best_src.resolve() != best_dst.resolve():
        best_dst.write_bytes(best_src.read_bytes())

    report = {
        "schema_version": "yolo_v9_wiseft_r6r7_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_meta": split_meta,
        "selected_pareto_tag": best_tag,
        "selected_weights": str(best_dst.relative_to(ROOT).as_posix()),
        "forgetting_constraints_met": constraints_met,
        "constraints": {"max_val_external_drop": 0.05, "max_val_aerial_drop": 0.02},
        "candidates": results,
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    (OUT / "yolo_v9_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSelected Pareto-best: {best_tag} (constraints_met={constraints_met}) -> {best_dst}")


if __name__ == "__main__":
    main()
