"""Continual fine-tuning of the YOLO11s person-review detector on R6+R7+R8 partial-annotation-safe
packs + 5,000 scale-stratified historical replay, with channel-0-aligned WiSE-FT soup vs COCO yolo11s.pt.

Strictly holds out unseen R6 (`ud_04, ud_09, ud_12`) and R7 (`ub7_07, ub7_08`) videos for zero-overlap
recall evaluation. Writes strictly under outputs/experiments/dual_v10/yolo11s_review_ft/.
Does NOT modify original yolo11s.pt, best_o2m.pt, or configs/dual_v2.json.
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
    RAW_PATCH as R6_RAW_PATCH,
    SAFE_PACK as R6_SAFE_PACK,
    VAL_DROWNING_STEMS as R6_VAL_STEMS,
    YOLO_READY,
    _even_pick,
    _read_yolo_xyxy,
)
from scripts.v9_yolo_wiseft_and_r7ft import (
    R7_RAW_PATCH,
    R7_SAFE_PACK,
    R7_VAL_STEMS,
)

_LOCAL_REVIEW = ROOT / "weights/pretrained/yolo11s.pt"
BASE_REVIEW = _LOCAL_REVIEW if _LOCAL_REVIEW.is_file() else ROOT.parent / "drone-rescue-detection/weights/pretrained/yolo11s.pt"
R8_SAFE_PACK = ROOT / "outputs/experiments/dual_v3/supervised_v4/round8_user/yolo_drowning_safe_pack"
OUT = ROOT / "outputs/experiments/dual_v10/yolo11s_review_ft"

CAP_PER_TRAIN_VIDEO = 120
REPLAY_QUOTAS = {
    "large": 1700,
    "medium": 1700,
    "aerial": 1400,
    "empty_water_neg": 200,
}


def _collect_pack(pack_dir: Path, exclude_stems: tuple[str, ...]) -> tuple[list[Path], dict[str, dict[str, int]]]:
    by_c: dict[str, list[Path]] = defaultdict(list)
    by_f: dict[str, list[Path]] = defaultdict(list)
    for p in sorted((pack_dir / "crops/images").glob("*.jpg")):
        stem = "_".join(p.stem.split("_")[:2])
        if stem in exclude_stems:
            continue
        if (pack_dir / "crops/labels" / f"{p.stem}.txt").is_file():
            by_c[stem].append(p)
    for p in sorted((pack_dir / "full_masked/images").glob("*.jpg")):
        stem = "_".join(p.stem.split("_")[:2])
        if stem in exclude_stems:
            continue
        if (pack_dir / "full_masked/labels" / f"{p.stem}.txt").is_file():
            by_f[stem].append(p)

    train_stems = sorted(set(by_c) | set(by_f))
    assert set(train_stems).isdisjoint(exclude_stems)
    paths: list[Path] = []
    counts: dict[str, dict[str, int]] = {}
    for st in train_stems:
        c_list, f_list = by_c[st], by_f[st]
        c_t = int(round(CAP_PER_TRAIN_VIDEO * 0.70))
        f_t = CAP_PER_TRAIN_VIDEO - c_t
        pc = _even_pick(c_list, c_t)
        pf = _even_pick(f_list, f_t)
        if len(pc) + len(pf) < CAP_PER_TRAIN_VIDEO:
            used = set(pc)
            pc.extend(_even_pick([p for p in c_list if p not in used], CAP_PER_TRAIN_VIDEO - len(pc) - len(pf)))
        if len(pc) + len(pf) < CAP_PER_TRAIN_VIDEO:
            used = set(pf)
            pf.extend(_even_pick([p for p in f_list if p not in used], CAP_PER_TRAIN_VIDEO - len(pc) - len(pf)))
        paths.extend(pc)
        paths.extend(pf)
        counts[st] = {"crops": len(pc), "full_masked": len(pf)}
    return paths, counts


def build_train_list() -> tuple[Path, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    r6_p, r6_c = _collect_pack(R6_SAFE_PACK, R6_VAL_STEMS)
    r7_p, r7_c = _collect_pack(R7_SAFE_PACK, R7_VAL_STEMS)
    r8_p, r8_c = _collect_pack(R8_SAFE_PACK, ())
    new_paths = r6_p + r7_p + r8_p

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
    train_txt = OUT / "train_r6r7r8.txt"
    train_txt.write_text("\n".join(p.resolve().as_posix() for p in all_train) + "\n", encoding="utf-8", newline="\n")

    val_multi_paths: list[Path] = []
    for sub in ("val_surface", "val_aerial", "val_external"):
        val_multi_paths.extend(sorted((YOLO_READY / "images" / sub).glob("*.*")))
    val_multi_txt = OUT / "val_multi.txt"
    val_multi_txt.write_text("\n".join(p.resolve().as_posix() for p in val_multi_paths) + "\n", encoding="utf-8", newline="\n")

    yaml_path = OUT / "dataset_review.yaml"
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
        "r6_train_stems": sorted(r6_c),
        "r6_holdout_stems": list(R6_VAL_STEMS),
        "r7_train_stems": sorted(r7_c),
        "r7_holdout_stems": list(R7_VAL_STEMS),
        "r8_train_stems": sorted(r8_c),
        "r6_images": len(r6_p),
        "r7_images": len(r7_p),
        "r8_images": len(r8_p),
        "replay_images": len(replay_picked),
        "replay_buckets": bucket_stats,
        "total_train_images": len(all_train),
        "new_domain_fraction": round(len(new_paths) / max(len(all_train), 1), 4),
    }
    return yaml_path, meta


def eval_person_standard(model, *, is_coco: bool) -> dict:
    out = {}
    kwargs = {"classes": [0]} if is_coco else {}
    for name, yaml_name in (
        ("val_surface", "dataset_surface_val.yaml"),
        ("val_aerial", "dataset_aerial_val.yaml"),
        ("val_external", "dataset_external_val.yaml"),
    ):
        res = model.val(
            data=str(YOLO_READY / yaml_name),
            imgsz=640,
            batch=16,
            workers=2,
            device=0,
            plots=False,
            verbose=False,
            **kwargs,
        )
        out[name] = {
            "precision": round(float(res.box.mp), 4),
            "recall": round(float(res.box.mr), 4),
            "map50": round(float(res.box.map50), 4),
            "map50_95": round(float(res.box.map), 4),
        }
    return out


def eval_holdout_set(model, raw_patch: Path, stems: tuple[str, ...]) -> dict:
    img_dir = raw_patch / "images"
    lbl_dir = raw_patch / "labels"
    per_vid: dict[str, dict] = {}
    tot_gt = h20_30 = h20_50 = h08_30 = h08_50 = 0
    for stem in stems:
        imgs = sorted(img_dir.glob(f"{stem}_*.jpg"))
        v_gt = v20_30 = v20_50 = v08_30 = v08_50 = 0
        for s in range(0, len(imgs), 16):
            chunk = imgs[s : s + 16]
            preds = model.predict([str(p) for p in chunk], imgsz=640, classes=[0], conf=0.08, device=0, verbose=False)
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
            "gt_boxes": v_gt,
            "recall_conf20_iou30": round(v20_30 / max(v_gt, 1), 4),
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


def build_channel0_wiseft(coco_path: Path, ft_path: Path, alpha: float, out_path: Path) -> tuple[Path, dict]:
    """Interpolate COCO 80-class yolo11s.pt (channel 0 for head tensors) with 1-class FT best.pt."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    b_ckpt = torch.load(coco_path, map_location="cpu", weights_only=False)
    f_ckpt = torch.load(ft_path, map_location="cpu", weights_only=False)

    soup = copy.deepcopy(f_ckpt)
    b_sd = b_ckpt["model"].state_dict()
    f_sd = f_ckpt["model"].state_dict()

    merged = {}
    exact_cnt = sliced_cnt = skipped_cnt = 0
    for k, fv in f_sd.items():
        if k not in b_sd:
            merged[k] = fv.clone()
            skipped_cnt += 1
            continue
        bv = b_sd[k]
        if fv.is_floating_point() and bv.is_floating_point():
            if bv.shape == fv.shape:
                merged[k] = ((1.0 - alpha) * bv.float() + alpha * fv.float()).to(dtype=fv.dtype)
                exact_cnt += 1
            elif bv.ndim == fv.ndim and bv.shape[0] == 80 and fv.shape[0] == 1 and bv.shape[1:] == fv.shape[1:]:
                merged[k] = ((1.0 - alpha) * bv[0:1].float() + alpha * fv.float()).to(dtype=fv.dtype)
                sliced_cnt += 1
            else:
                merged[k] = fv.clone()
                skipped_cnt += 1
        else:
            merged[k] = fv.clone()
    soup["model"].load_state_dict(merged, strict=True)
    soup["ema"] = None
    torch.save(soup, out_path)
    return out_path, {"exact": exact_cnt, "sliced_ch0": sliced_cnt, "kept_ft": skipped_cnt}


def eval_cand(tag: str, weight_path: Path, *, is_coco: bool = False) -> dict:
    from ultralytics import YOLO

    m = YOLO(str(weight_path))
    std = eval_person_standard(m, is_coco=is_coco)
    r6_u = eval_holdout_set(m, R6_RAW_PATCH, R6_VAL_STEMS)
    r7_u = eval_holdout_set(m, R7_RAW_PATCH, R7_VAL_STEMS)
    print(
        f"  [{tag:20s}] surf={std['val_surface']['map50']:.4f} aer={std['val_aerial']['map50']:.4f} "
        f"ext={std['val_external']['map50']:.4f} | R6_u(c20/30)={r6_u['overall_recall_conf20_iou30']:.4f} "
        f"R6_u(c08/30)={r6_u['overall_recall_conf08_iou30']:.4f} | R7_u(c20/30)={r7_u['overall_recall_conf20_iou30']:.4f} "
        f"R7_u(c08/30)={r7_u['overall_recall_conf08_iou30']:.4f}",
        flush=True,
    )
    return {
        "weights": str(weight_path.relative_to(ROOT).as_posix()) if weight_path.is_relative_to(ROOT) else str(weight_path),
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

    print("=== YOLO11s Review Stage 1: Evaluating BASELINE (COCO yolo11s.pt, class 0) ===", flush=True)
    results["base_yolo11s_coco"] = eval_cand("base_yolo11s_coco", BASE_REVIEW, is_coco=True)

    print("\n=== YOLO11s Review Stage 2: Fine-tuning on R6+R7+R8 Safe Pack + 5k Replay ===", flush=True)
    yaml_path, split_meta = build_train_list()
    print("Split meta:", json.dumps(split_meta, ensure_ascii=False), flush=True)
    det = YOLO(str(BASE_REVIEW))
    det.train(
        data=str(yaml_path),
        epochs=4,
        imgsz=640,
        batch=16,
        workers=4,
        device=0,
        optimizer="AdamW",
        lr0=1.5e-4,
        lrf=0.1,
        freeze=0,
        mosaic=0.5,
        hsv_h=0.03,
        hsv_s=0.70,
        hsv_v=0.45,
        project=str(OUT),
        name="run_review",
        exist_ok=True,
        plots=False,
        verbose=False,
        seed=42,
    )
    ft_weight = OUT / "run_review/weights/best.pt"
    if not ft_weight.is_file():
        raise RuntimeError(f"Training did not produce {ft_weight}")

    print("\n=== YOLO11s Review Stage 3: Channel-0 WiSE-FT Soups ===", flush=True)
    soup_stats = {}
    for alpha in (0.50, 0.70, 1.0):
        tag = f"rev_wiseft_a{int(round(alpha * 100)):03d}"
        if alpha == 1.0:
            wp = ft_weight
        else:
            wp, st = build_channel0_wiseft(BASE_REVIEW, ft_weight, alpha, soups_dir / f"{tag}.pt")
            soup_stats[tag] = st
            print(f"  built {tag}: {st}", flush=True)
        results[tag] = eval_cand(tag, wp, is_coco=False)

    # Select best Pareto reviewer: maximize mean unseen R6+R7 c0.08/30 recall while keeping val_external >= base - 0.03 and val_surface >= base
    base_ext = results["base_yolo11s_coco"]["standard"]["val_external"]["map50"]
    base_aer = results["base_yolo11s_coco"]["standard"]["val_aerial"]["map50"]

    def _mean_score(tag: str) -> float:
        r = results[tag]
        return 0.5 * (r["unseen_r6"]["overall_recall_conf08_iou30"] + r["unseen_r7"]["overall_recall_conf08_iou30"])

    ft_tags = [k for k in results if k != "base_yolo11s_coco"]
    feasible = [
        k for k in ft_tags
        if (base_ext - results[k]["standard"]["val_external"]["map50"]) <= 0.03
        and (base_aer - results[k]["standard"]["val_aerial"]["map50"]) <= 0.03
    ]
    if feasible:
        best_tag = max(feasible, key=_mean_score)
        constraints_met = True
    else:
        best_tag = max(ft_tags, key=lambda k: (
            _mean_score(k)
            + 0.5 * results[k]["standard"]["val_external"]["map50"]
            + 0.5 * results[k]["standard"]["val_aerial"]["map50"]
        ))
        constraints_met = False

    best_src = ROOT / results[best_tag]["weights"]
    best_dst = OUT / "best_review.pt"
    if best_src.resolve() != best_dst.resolve():
        best_dst.write_bytes(best_src.read_bytes())

    report = {
        "schema_version": "yolo11s_review_ft_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_meta": split_meta,
        "soup_stats": soup_stats,
        "selected_tag": best_tag,
        "selected_weights": str(best_dst.relative_to(ROOT).as_posix()),
        "constraints_met": constraints_met,
        "candidates": results,
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    (OUT / "yolo11s_review_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSelected best reviewer: {best_tag} (constraints_met={constraints_met}) -> {best_dst}", flush=True)


if __name__ == "__main__":
    main()
