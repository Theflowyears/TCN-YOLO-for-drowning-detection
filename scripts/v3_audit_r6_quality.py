"""Comprehensive 7-dimension quantitative quality audit for R6 human keyframe dataset
and unified R1-R6 dual-branch dataset.

Writes outputs/experiments/dual_v3/supervised_v4/round6_user/quality_audit.json.
Does NOT modify datasets, configs, or default weights, and does NOT start training.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.temporal.normality import load_normality_checkpoint, low_motion_indicator
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.tracking.geometry import iou
from scripts.historical_holdouts import identity
from scripts.train_video_clip_head import load_blocked_groups

SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
R6 = SUP / "round6_user"
YOLO_DIR = R6 / "yolo_drowning_patch"
ACQ = ROOT / "outputs/experiments/dual_v3/acquisition/user_drowning_20261224"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"

DET_WEIGHT = ROOT / "outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt"
V5_SURF = ROOT / "outputs/experiments/dual_v5/motion_tcn_v5_surface.pth"
V5_AER = ROOT / "outputs/experiments/dual_v5/motion_tcn_v5_aerial.pth"
V5_NORM = ROOT / "outputs/experiments/dual_v4/normality_v4.pth"


def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney U with tie handling
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = y_score[order]
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    n_pos = len(pos)
    n_neg = len(neg)
    sum_pos = float(ranks[y_true == 1].sum())
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def greedy_5fold_balance(group_counts: dict[str, int]) -> dict:
    if len(group_counts) < 5:
        return {"num_groups": len(group_counts), "max_train_group_share": 1.0, "meets_15pct_rule": False}
    folds: list[list[str]] = [[] for _ in range(5)]
    fold_totals = [0] * 5
    for g, cnt in sorted(group_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        i = min(range(5), key=lambda k: fold_totals[k])
        folds[i].append(g)
        fold_totals[i] += cnt
    worst = 0.0
    for i in range(5):
        held = set(folds[i])
        tr = {g: c for g, c in group_counts.items() if g not in held}
        tot = sum(tr.values())
        if tot:
            worst = max(worst, max(tr.values()) / tot)
    return {
        "num_groups": len(group_counts),
        "max_train_group_share": round(worst, 6),
        "meets_15pct_rule": worst <= 0.15,
    }


def main() -> None:
    from ultralytics import YOLO

    kf_data = json.loads((R6 / "keyframes_r6.json").read_text(encoding="utf-8"))
    build_sum = json.loads((R6 / "human_build_summary.json").read_text(encoding="utf-8"))
    ds_sum = json.loads((SUP / "dataset_summary.json").read_text(encoding="utf-8"))
    manifest = {m["stem"]: m for m in json.loads((ACQ / "manifest.json").read_text(encoding="utf-8"))}

    r6_rows = [
        json.loads(l)
        for l in (R6 / "human_keyframe_windows.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    tcn = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)

    # Probe video pixel dimensions
    vid_dims: dict[str, tuple[int, int]] = {}
    for stem, m in manifest.items():
        cap = cv2.VideoCapture(m["path"])
        try:
            vid_dims[stem] = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1))
        finally:
            cap.release()

    # 1 & 2 & 3. Scale, Precision/Continuity, Box Size Diversity
    dts: list[float] = []
    max_gap_by_track: list[tuple[str, float]] = []
    sudden_jumps: list[dict] = []
    tiny_boxes = 0
    total_kfs = 0
    total_annot_sec = 0.0
    role_tracks: Counter[str] = Counter()
    role_kfs: Counter[str] = Counter()
    norm_hs: list[float] = []
    px_hs: list[float] = []
    aspects: list[float] = []
    per_vid_geom: dict[str, dict] = {}

    for stem, entry in sorted(kf_data.get("videos", {}).items()):
        tracks = entry.get("tracks") or []
        if not tracks:
            continue
        vw, vh = vid_dims.get(stem, (1, 1))
        v_hs, v_pxhs = [], []
        v_kfs = 0
        v_sec = 0.0
        for tr in tracks:
            role = tr.get("role", "distress_pos")
            kfs = sorted(tr.get("keyframes") or [], key=lambda k: float(k["t"]))
            role_tracks[role] += 1
            role_kfs[role] += len(kfs)
            total_kfs += len(kfs)
            v_kfs += len(kfs)
            if len(kfs) >= 2:
                span = float(kfs[-1]["t"]) - float(kfs[0]["t"])
                total_annot_sec += span
                v_sec += span
                t_dts = [float(kfs[i + 1]["t"]) - float(kfs[i]["t"]) for i in range(len(kfs) - 1)]
                dts.extend(t_dts)
                max_gap_by_track.append((f"{stem}:{tr.get('id')}", round(max(t_dts), 3)))
                for i in range(len(kfs) - 1):
                    a, b = kfs[i]["box"], kfs[i + 1]["box"]
                    acx, acy = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
                    bcx, bcy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
                    diag = max(math.hypot(a[2] - a[0], a[3] - a[1]), math.hypot(b[2] - b[0], b[3] - b[1]), 1e-4)
                    disp = math.hypot(bcx - acx, bcy - acy)
                    if disp > 1.5 * diag:
                        sudden_jumps.append({
                            "stem": stem,
                            "track": tr.get("id"),
                            "t_from": round(float(kfs[i]["t"]), 2),
                            "t_to": round(float(kfs[i + 1]["t"]), 2),
                            "disp_over_diag": round(disp / diag, 2),
                        })
            for k in kfs:
                x1, y1, x2, y2 = k["box"]
                bw, bh = abs(x2 - x1), abs(y2 - y1)
                if bw < 0.01 or bh < 0.01:
                    tiny_boxes += 1
                norm_hs.append(bh)
                px_hs.append(bh * vh)
                v_hs.append(bh)
                v_pxhs.append(bh * vh)
                aspects.append(bw / max(bh, 1e-4))
        per_vid_geom[stem] = {
            "tracks": len(tracks),
            "keyframes": v_kfs,
            "annotated_sec": round(v_sec, 1),
            "resolution": f"{vw}x{vh}",
            "median_norm_h": round(float(np.median(v_hs)), 4),
            "median_px_h": round(float(np.median(v_pxhs)), 1),
            "view_majority": Counter(r["view"] for r in r6_rows if r["stem"] == stem).most_common(1)[0][0]
            if any(r["stem"] == stem for r in r6_rows) else "none",
        }

    max_gap_by_track.sort(key=lambda kv: -kv[1])

    # 4. Old YOLO Blind-Spot Quantification
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    det = YOLO(str(DET_WEIGHT))
    img_dir = YOLO_DIR / "images"
    lbl_dir = YOLO_DIR / "labels"

    by_stem_imgs: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(img_dir.glob("*.jpg")):
        stem = "_".join(p.stem.split("_")[:2])
        by_stem_imgs[stem].append(p)

    yolo_per_vid: dict[str, dict] = {}
    tot_gt = 0
    hits_20_30 = hits_20_50 = hits_08_30 = hits_08_50 = 0
    for stem, imgs in sorted(by_stem_imgs.items()):
        # Up to 8 evenly spaced images per video
        if len(imgs) > 8:
            idxs = np.linspace(0, len(imgs) - 1, 8, dtype=int)
            sample = [imgs[i] for i in idxs]
        else:
            sample = imgs
        v_gt = v_20_30 = v_20_50 = v_08_30 = v_08_50 = 0
        for im_p in sample:
            lp = lbl_dir / f"{im_p.stem}.txt"
            if not lp.is_file():
                continue
            gts = []
            for ln in lp.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    gts.append((cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5))
            if not gts:
                continue
            pred = det.predict(str(im_p), imgsz=1280, classes=[0], conf=0.08, device=device, verbose=False)[0]
            p_boxes = pred.boxes.xyxyn.tolist() if pred.boxes is not None and len(pred.boxes) > 0 else []
            p_confs = pred.boxes.conf.tolist() if pred.boxes is not None and len(pred.boxes) > 0 else []
            p20 = [tuple(b) for b, c in zip(p_boxes, p_confs) if c >= 0.20]
            p08 = [tuple(b) for b, c in zip(p_boxes, p_confs) if c >= 0.08]
            for gb in gts:
                v_gt += 1
                best20 = max((iou(gb, pb) for pb in p20), default=0.0)
                best08 = max((iou(gb, pb) for pb in p08), default=0.0)
                if best20 >= 0.30:
                    v_20_30 += 1
                if best20 >= 0.50:
                    v_20_50 += 1
                if best08 >= 0.30:
                    v_08_30 += 1
                if best08 >= 0.50:
                    v_08_50 += 1
        tot_gt += v_gt
        hits_20_30 += v_20_30
        hits_20_50 += v_20_50
        hits_08_30 += v_08_30
        hits_08_50 += v_08_50
        yolo_per_vid[stem] = {
            "sampled_imgs": len(sample),
            "gt_boxes": v_gt,
            "recall_conf20_iou30": round(v_20_30 / max(v_gt, 1), 3),
            "recall_conf20_iou50": round(v_20_50 / max(v_gt, 1), 3),
            "recall_conf08_iou30": round(v_08_30 / max(v_gt, 1), 3),
            "recall_conf08_iou50": round(v_08_50 / max(v_gt, 1), 3),
        }

    # 5. Zero-Shot V5b TCN & Normality Diversity Check
    surf_m, _ = load_tcn_checkpoint(V5_SURF, device=device)
    aer_m, _ = load_tcn_checkpoint(V5_AER, device=device)
    norm_m, _ = load_normality_checkpoint(V5_NORM, device=device)

    x_all = tcn["x"]
    m_all = tcn["mask"]
    y_all = tcn["y"].numpy()
    views = tcn["views"]
    groups = tcn["groups"]
    roles = tcn["roles"]

    v5_probs = np.zeros(len(y_all), dtype=np.float32)
    with torch.no_grad():
        for vw, mod in (("surface", surf_m), ("aerial", aer_m)):
            idxs = [i for i, v in enumerate(views) if v == vw]
            if not idxs:
                continue
            bx = x_all[idxs].to(device)
            bm = m_all[idxs].to(device)
            outs = []
            for s in range(0, len(bx), 64):
                wl, _ = mod(bx[s : s + 64], bm[s : s + 64])
                outs.append(torch.softmax(wl, dim=-1)[:, 1].cpu().numpy())
            for ii, p in zip(idxs, np.concatenate(outs), strict=True):
                v5_probs[ii] = float(p)
        n_out = norm_m.score(x_all.to(device), m_all.to(device))
        anom_scores = n_out["anomaly"].cpu().numpy()
        low_flags = n_out["low_motion"].cpu().numpy().astype(bool)

    is_r6 = np.array([g.startswith("user_drowning:") for g in groups])
    is_r6_pos = is_r6 & (y_all == 1)
    is_r15_neg = (~is_r6) & (y_all == 0)
    is_r15_norm = (~is_r6) & np.array(["normal" in r for r in roles])
    is_r15_pos = (~is_r6) & (y_all == 1)

    tcn_per_vid: dict[str, dict] = {}
    for stem in sorted(per_vid_geom):
        grp = f"user_drowning:{stem}"
        idx_pos = np.array([(g == grp and int(l) == 1) for g, l in zip(groups, y_all)])
        if not idx_pos.any():
            continue
        tcn_per_vid[stem] = {
            "pos_windows": int(idx_pos.sum()),
            "v5b_mean_prob": round(float(v5_probs[idx_pos].mean()), 3),
            "v5b_recall_050": round(float((v5_probs[idx_pos] >= 0.50).mean()), 3),
            "anom_median": round(float(np.median(anom_scores[idx_pos])), 3),
            "passive_low_motion_frac": round(float(low_flags[idx_pos].mean()), 3),
        }

    # 6. Group Balance & Cap Sensitivity
    grp_cnt = Counter(g for g in groups if g != "mobdrone:official_training")
    pos_grp_cnt = Counter(g for g, l in zip(groups, y_all) if int(l) == 1)
    cap_checks = {}
    for cap in (None, 60, 40, 25):
        if cap is None:
            cc = dict(grp_cnt)
            key = "uncapped"
        else:
            cc = {g: min(c, cap) for g, c in grp_cnt.items()}
            key = f"cap_{cap}"
        cap_checks[key] = greedy_5fold_balance(cc)

    # 7. Hygiene & Zero Leakage
    blocked = load_blocked_groups()
    diag_shas = {
        json.loads(l)["video_sha256"]
        for l in (CAT / "val_video_diagnostic.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("video_sha256")
    }
    aligned_ok = (
        tcn["window_ids"] == sem["window_ids"]
        and torch.equal(tcn["y"], sem["y"])
        and bool(torch.isfinite(tcn["x"]).all())
        and bool(torch.isfinite(sem["X"]).all())
    )

    audit = {
        "schema_version": "r6_quality_audit_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scale_and_roles": {
            "videos_annotated": build_sum["videos_with_annotations"],
            "videos_skipped": ["ud_13"],
            "tracks_by_role": dict(role_tracks),
            "keyframes_total": total_kfs,
            "keyframes_by_role": dict(role_kfs),
            "annotated_seconds_total": round(total_annot_sec, 1),
            "r6_tcn_windows": build_sum["total_tcn_windows"],
            "r6_by_role": build_sum["by_role"],
            "r6_by_view": build_sum["by_view"],
            "r6_yolo_patch": build_sum["yolo_patch"],
            "unified_r1_r6_aligned_windows": ds_sum["aligned_windows"],
            "unified_r1_r6_pos": ds_sum["positive_windows"],
            "unified_r1_r6_neg": ds_sum["negative_windows"],
            "unified_r1_r6_groups": ds_sum["unique_groups"],
            "unified_r1_r6_by_view_tier_label": ds_sum["by_view_tier_label"],
        },
        "precision_and_continuity": {
            "kf_interval_dt_median_s": round(float(np.median(dts)), 3) if dts else None,
            "kf_interval_dt_p95_s": round(float(np.percentile(dts, 95)), 3) if dts else None,
            "kf_interval_dt_max_s": round(float(max(dts)), 3) if dts else None,
            "top5_max_gap_tracks": max_gap_by_track[:5],
            "sudden_jumps_gt_1p5diag_count": len(sudden_jumps),
            "sudden_jumps_sample": sudden_jumps[:10],
            "tiny_boxes_lt_001": tiny_boxes,
        },
        "scale_and_view_diversity": {
            "norm_h_quantiles": {
                "min": round(float(np.min(norm_hs)), 4),
                "p10": round(float(np.percentile(norm_hs, 10)), 4),
                "median": round(float(np.median(norm_hs)), 4),
                "p90": round(float(np.percentile(norm_hs, 90)), 4),
                "max": round(float(np.max(norm_hs)), 4),
            },
            "px_h_quantiles": {
                "min": round(float(np.min(px_hs)), 1),
                "p10": round(float(np.percentile(px_hs, 10)), 1),
                "median": round(float(np.median(px_hs)), 1),
                "p90": round(float(np.percentile(px_hs, 90)), 1),
                "max": round(float(np.max(px_hs)), 1),
            },
            "aspect_w_over_h_median": round(float(np.median(aspects)), 3),
            "per_video": per_vid_geom,
        },
        "old_yolo_blind_spot": {
            "detector": str(DET_WEIGHT.relative_to(ROOT).as_posix()),
            "sampled_gt_boxes": tot_gt,
            "overall_recall_conf20_iou30": round(hits_20_30 / max(tot_gt, 1), 4),
            "overall_recall_conf20_iou50": round(hits_20_50 / max(tot_gt, 1), 4),
            "overall_recall_conf08_iou30": round(hits_08_30 / max(tot_gt, 1), 4),
            "overall_recall_conf08_iou50": round(hits_08_50 / max(tot_gt, 1), 4),
            "per_video": yolo_per_vid,
        },
        "zeroshot_v5b_and_motion": {
            "r6_pos_count": int(is_r6_pos.sum()),
            "r15_pos_count": int(is_r15_pos.sum()),
            "r15_neg_count": int(is_r15_neg.sum()),
            "r6_pos_v5b_mean_prob": round(float(v5_probs[is_r6_pos].mean()), 4),
            "r15_pos_v5b_mean_prob": round(float(v5_probs[is_r15_pos].mean()), 4),
            "r15_neg_v5b_mean_prob": round(float(v5_probs[is_r15_neg].mean()), 4),
            "r6_pos_v5b_recall_050": round(float((v5_probs[is_r6_pos] >= 0.50).mean()), 4),
            "r6_pos_vs_r15_neg_v5b_auroc": roc_auc_binary(
                np.concatenate([np.ones(is_r6_pos.sum()), np.zeros(is_r15_neg.sum())]),
                np.concatenate([v5_probs[is_r6_pos], v5_probs[is_r15_neg]]),
            ),
            "r6_pos_vs_r15_norm_anomaly_auroc": roc_auc_binary(
                np.concatenate([np.ones(is_r6_pos.sum()), np.zeros(is_r15_norm.sum())]),
                np.concatenate([anom_scores[is_r6_pos], anom_scores[is_r15_norm]]),
            ),
            "r6_pos_anomaly_median": round(float(np.median(anom_scores[is_r6_pos])), 4),
            "r15_norm_anomaly_median": round(float(np.median(anom_scores[is_r15_norm])), 4),
            "r6_pos_passive_low_motion_frac": round(float(low_flags[is_r6_pos].mean()), 4),
            "r15_pos_passive_low_motion_frac": round(float(low_flags[is_r15_pos].mean()), 4),
            "per_video": tcn_per_vid,
        },
        "group_balance": {
            "top_pos_groups": dict(pos_grp_cnt.most_common(8)),
            "top_pos_group_share": round(pos_grp_cnt.most_common(1)[0][1] / max(sum(pos_grp_cnt.values()), 1), 4),
            "r6_share_of_all_pos": round(int(is_r6_pos.sum()) / max(int((y_all == 1).sum()), 1), 4),
            "five_fold_cap_sensitivity": cap_checks,
        },
        "hygiene": {
            "blocked_overlap": sum(1 for g in groups if identity(g) in blocked),
            "regression_overlap": sum(1 for s in tcn["source_shas"] if s in diag_shas),
            "dual_branch_aligned_and_finite": aligned_ok,
        },
    }

    out_p = R6 / "quality_audit.json"
    out_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
