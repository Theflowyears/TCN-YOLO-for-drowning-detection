"""Comprehensive quantitative quality & usefulness audit for Round 7 (R7), plus:
  1. Zero-shot blind evaluation of dual_v8 (TCN, Semantic, Joint 70/30) on R7 aligned windows
  2. Zero-shot YOLO recall comparison (best_o2m, dual_v7, dual_v8_replay10k) on R7 human boxes
  3. Empirical test of User Idea #1 (long-horizon displacement / circling / confinement ratio)
     across ALL R6 + R7 pure human dense 10 Hz tracks at H in {1.6s, 4.0s, 6.0s, 8.0s}.

Writes outputs/experiments/dual_v3/supervised_v4/round7_user/quality_audit.json.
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

from drone_rescue.inference.dual import fuse
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VideoClipClassifier
from drone_rescue.tracking.geometry import iou
from v3_audit_r6_quality import roc_auc_binary
from v3_build_r6_from_keyframes import interpolate_track_boxes

SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
R6 = SUP / "round6_user"
R7 = SUP / "round7_user"
R6_ACQ = ROOT / "outputs/experiments/dual_v3/acquisition/user_drowning_20261224"
R7_ACQ = ROOT / "outputs/experiments/dual_v3/acquisition/user_batch_20261225"

V8_DIR = ROOT / "outputs/experiments/dual_v8/multi_water"
V8_TCN_SURF = V8_DIR / "motion_tcn_v8_surface.pth"
V8_SEM = V8_DIR / "semantic_v8.pth"
V8_REP = V8_DIR / "experiment_report.json"

YOLO_WEIGHTS = {
    "best_o2m": ROOT / "outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt",
    "v7_drowning_ft": ROOT / "outputs/experiments/dual_v7/yolo_drowning_ft/run/weights/best.pt",
    "v8_replay10k": ROOT / "outputs/experiments/dual_v8/yolo_replay10k/run/weights/best.pt",
}


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-arr))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _water_condition_r7(group: str, view: str) -> str:
    g = group.lower()
    if view == "aerial" or "mobdrone" in g or "dji_" in g:
        return "aerial_sea"
    if any(k in g for k in ("ub7_01", "ub7_03", "ub7_07", "ud_08", "ud_09", "ud_10", "ud_12", "river", "lake")):
        return "river_reservoir_murky"
    if any(k in g for k in ("ub7_02", "ub7_04", "ub7_05", "ub7_06", "ub7_08", "ub7_09", "ub7_10",
                            "ud_01", "ud_02", "ud_03", "ud_05", "ud_06", "ud_07", "ud_11",
                            "pool", "underwa", "swim_safety", "caitou", "randhana")):
        return "pool_indoor"
    return "open_ocean_choppy"


def _dhash_compare(path_a: str, path_b: str, samples: int = 30) -> dict:
    def _hashes(p: str) -> list[np.ndarray]:
        cap = cv2.VideoCapture(p)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        out = []
        for frac in np.linspace(0.05, 0.95, samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(nf * frac))
            ok, fr = cap.read()
            if not ok:
                continue
            g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (9, 8))
            out.append((g[:, 1:] > g[:, :-1]).flatten())
        cap.release()
        return out

    ha, hb = _hashes(path_a), _hashes(path_b)
    if not ha or not hb:
        return {"min_hamming": -1, "close_frames_le10": 0, "samples": len(ha)}
    dists = [min(int(np.sum(a != b)) for b in hb) for a in ha]
    return {
        "min_hamming": min(dists),
        "close_frames_le10": sum(1 for d in dists if d <= 10),
        "samples": len(ha),
    }


def _annotation_quality(kf_data: dict, r7_manifest: dict) -> dict:
    dts: list[float] = []
    sudden_jumps: list[dict] = []
    tiny_boxes = 0
    total_boxes = 0
    track_stats: list[dict] = []

    for stem, vs in sorted(kf_data.get("videos", {}).items()):
        m = r7_manifest.get(stem, {})
        w_px = max(1, int(m.get("width") or 1))
        h_px = max(1, int(m.get("height") or 1))
        for tr in vs.get("tracks") or []:
            kfs = sorted(tr.get("keyframes") or [], key=lambda k: float(k["t"]))
            if not kfs:
                continue
            for k in kfs:
                x1, y1, x2, y2 = k["box"]
                bw_px = (x2 - x1) * w_px
                bh_px = (y2 - y1) * h_px
                total_boxes += 1
                if min(bw_px, bh_px) < 8:
                    tiny_boxes += 1
            max_dt = 0.0
            for a, b in zip(kfs, kfs[1:]):
                dt = float(b["t"]) - float(a["t"])
                dts.append(dt)
                max_dt = max(max_dt, dt)
                ca = ((a["box"][0] + a["box"][2]) * 0.5, (a["box"][1] + a["box"][3]) * 0.5)
                cb = ((b["box"][0] + b["box"][2]) * 0.5, (b["box"][1] + b["box"][3]) * 0.5)
                dist = math.hypot(cb[0] - ca[0], cb[1] - ca[1])
                if dt > 0 and dist / dt > 0.35:
                    sudden_jumps.append({"stem": stem, "track": tr["id"], "t": round(float(b["t"]), 2), "dt": round(dt, 2), "dist_per_s": round(dist / dt, 3)})
            span = float(kfs[-1]["t"]) - float(kfs[0]["t"]) if len(kfs) >= 2 else 0.0
            track_stats.append({
                "stem": stem,
                "track": tr["id"],
                "role": tr["role"],
                "keyframes": len(kfs),
                "span_s": round(span, 2),
                "max_dt_s": round(max_dt, 2),
            })

    return {
        "annotated_videos": len({t["stem"] for t in track_stats}),
        "skipped_videos": [s for s in sorted(r7_manifest) if s not in {t["stem"] for t in track_stats}],
        "total_tracks": len(track_stats),
        "total_keyframes": total_boxes,
        "tiny_boxes_lt8px": tiny_boxes,
        "dt_median_s": round(float(np.median(dts)), 3) if dts else 0.0,
        "dt_p95_s": round(float(np.percentile(dts, 95)), 3) if dts else 0.0,
        "dt_max_s": round(float(max(dts)), 3) if dts else 0.0,
        "sudden_jumps_gt035_per_s": len(sudden_jumps),
        "sudden_jump_examples": sudden_jumps[:5],
        "role_tracks": dict(Counter(t["role"] for t in track_stats)),
        "track_stats": track_stats,
    }


def _eval_v8_zeroshot_on_r7(tcn: dict, sem: dict) -> dict:
    v8_rep = json.loads(V8_REP.read_text(encoding="utf-8"))
    platt_tcn = v8_rep["calibrations_oof_only"]["best_V8_TCN_platt"]
    platt_sem = v8_rep["calibrations_oof_only"]["semantic_v8_platt"]

    idx = [i for i, g in enumerate(tcn["groups"]) if str(g).startswith("user_batch_r7:")]
    if not idx:
        return {"count": 0}

    x_m = tcn["x"][idx].float()
    mask_m = tcn["mask"][idx].bool()
    x_s = sem["X"][idx].float()
    y = tcn["y"][idx].numpy().astype(int)
    groups = [str(tcn["groups"][i]) for i in idx]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tcn_model, _ = load_tcn_checkpoint(V8_TCN_SURF, device=device)
    tcn_model.eval()
    with torch.no_grad():
        logits_m = tcn_model(x_m.to(device), mask_m.to(device))[0]
        p_tcn_raw = torch.softmax(logits_m, dim=-1)[:, 1].cpu().numpy()

    sem_ckpt = torch.load(V8_SEM, map_location="cpu", weights_only=False)
    sem_model = VideoClipClassifier(feature_dim=VIDEO_CLIP_DIM)
    sem_model.load_state_dict(sem_ckpt["state_dict"], strict=True)
    sem_model.eval()
    with torch.no_grad():
        x_s_norm = x_s / x_s.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        logits_s = sem_model(x_s_norm.unsqueeze(1))
        if isinstance(logits_s, tuple):
            logits_s = logits_s[0]
        p_sem_raw = torch.softmax(logits_s, dim=-1)[:, 1].cpu().numpy()

    p_tcn_c1 = _sigmoid(platt_tcn[0] * _logit(p_tcn_raw) + platt_tcn[1])
    p_sem_c1 = _sigmoid(platt_sem[0] * _logit(p_sem_raw) + platt_sem[1])
    p_joint_raw = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_tcn_raw, p_sem_raw)])
    p_joint_c1 = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_tcn_c1, p_sem_c1)])

    def _metrics(probs: np.ndarray, thr: float = 0.50) -> dict:
        pred = (probs >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        rec = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        return {
            "roc_auc": roc_auc_binary(y, probs),
            "bal_acc": round(0.5 * (rec + spec), 4),
            "pos_recall": round(rec, 4),
            "neg_specificity": round(spec, 4),
            "fpr": round(fp / max(tn + fp, 1), 4),
            "mean_pos_prob": round(float(probs[y == 1].mean()), 4),
            "mean_neg_prob": round(float(probs[y == 0].mean()), 4),
        }

    per_video = {}
    for g in sorted(set(groups)):
        gi = [k for k, gg in enumerate(groups) if gg == g]
        yk = y[gi]
        label = int(yk[0])
        per_video[g] = {
            "count": len(gi),
            "label": label,
            "tcn_raw_mean": round(float(p_tcn_raw[gi].mean()), 4),
            "sem_raw_mean": round(float(p_sem_raw[gi].mean()), 4),
            "joint_raw_mean": round(float(p_joint_raw[gi].mean()), 4),
            "tcn_hit_at50": round(float(((p_tcn_raw[gi] >= 0.5) == yk).mean()), 4),
            "sem_hit_at50": round(float(((p_sem_raw[gi] >= 0.5) == yk).mean()), 4),
            "joint_hit_at50": round(float(((p_joint_raw[gi] >= 0.5) == yk).mean()), 4),
        }

    return {
        "count": len(idx),
        "pos": int((y == 1).sum()),
        "neg": int((y == 0).sum()),
        "v8_tcn_raw": _metrics(p_tcn_raw, 0.50),
        "v8_tcn_platt": _metrics(p_tcn_c1, 0.50),
        "v8_sem_raw": _metrics(p_sem_raw, 0.50),
        "v8_sem_platt": _metrics(p_sem_c1, 0.50),
        "v8_joint_70_30_raw": _metrics(p_joint_raw, 0.50),
        "v8_joint_70_30_platt": _metrics(p_joint_c1, 0.50),
        "per_video": per_video,
    }


def _eval_yolo_zeroshot_on_r7(r7_manifest: dict) -> dict:
    from ultralytics import YOLO

    img_dir = R7 / "yolo_drowning_patch/images"
    lbl_dir = R7 / "yolo_drowning_patch/labels"
    imgs = sorted(img_dir.glob("*.jpg"))
    if not imgs:
        return {"images": 0}

    # Subsample evenly up to 320 frames if very large, keeping all minority videos
    by_stem: dict[str, list[Path]] = defaultdict(list)
    for p in imgs:
        stem = "_".join(p.stem.split("_")[:2])
        by_stem[stem].append(p)
    eval_imgs: list[tuple[str, Path, list[tuple[float, float, float, float]]]] = []
    for stem, plist in sorted(by_stem.items()):
        cap_n = 80
        if len(plist) > cap_n:
            idxs = np.linspace(0, len(plist) - 1, cap_n, dtype=int)
            plist = [plist[i] for i in idxs]
        for p in plist:
            lp = lbl_dir / f"{p.stem}.txt"
            if not lp.is_file():
                continue
            gts = []
            for ln in lp.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) != 5:
                    continue
                _, cx, cy, bw, bh = map(float, parts)
                gts.append((cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5))
            if gts:
                eval_imgs.append((stem, p, gts))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = {}
    loaded_imgs = [cv2.imread(str(p)) for _, p, _ in eval_imgs]

    for name, wp in YOLO_WEIGHTS.items():
        if not wp.is_file():
            continue
        det = YOLO(str(wp))
        preds_all = []
        for s in range(0, len(loaded_imgs), 16):
            preds_all.extend(det.predict(loaded_imgs[s : s + 16], imgsz=768, classes=[0], conf=0.05, device=device, verbose=False))

        stat = {}
        for conf_thr in (0.20, 0.08):
            for iou_thr in (0.30, 0.50):
                tot_gt = tot_hit = 0
                pos_gt = pos_hit = 0
                neg_gt = neg_hit = 0
                for (stem, _, gts), pr in zip(eval_imgs, preds_all, strict=True):
                    pboxes = []
                    if pr.boxes is not None and len(pr.boxes) > 0:
                        for b, cf in zip(pr.boxes.xyxyn.tolist(), pr.boxes.conf.tolist()):
                            if cf >= conf_thr:
                                pboxes.append(tuple(float(v) for v in b))
                    is_neg = r7_manifest.get(stem, {}).get("default_role") == "normal_swim_neg"
                    for gb in gts:
                        hit = any(iou(gb, pb) >= iou_thr for pb in pboxes)
                        tot_gt += 1
                        tot_hit += int(hit)
                        if is_neg:
                            neg_gt += 1
                            neg_hit += int(hit)
                        else:
                            pos_gt += 1
                            pos_hit += int(hit)
                key = f"c{conf_thr:.2f}_iou{int(iou_thr*100)}"
                stat[key] = {
                    "all_recall": round(tot_hit / max(tot_gt, 1), 4),
                    "drowning_recall": round(pos_hit / max(pos_gt, 1), 4),
                    "normal_swim_recall": round(neg_hit / max(neg_gt, 1), 4),
                    "gt_total": tot_gt,
                    "gt_drowning": pos_gt,
                    "gt_normal": neg_gt,
                }
        results[name] = stat

    return {"sampled_images": len(eval_imgs), "models": results}


def _idea1_long_horizon_ablation(r6_kf: dict, r6_man: dict, r7_kf: dict, r7_man: dict) -> dict:
    """Empirically test Idea #1 (long-horizon net displacement, straightness, confinement radius)
    on ALL R6 + R7 pure human dense 10 Hz tracks."""
    horizons = [1.6, 4.0, 6.0, 8.0]
    metrics_by_h: dict[str, dict[str, list[float]]] = {
        f"{h:.1f}s": defaultdict(list) for h in horizons
    }
    labels_by_h: dict[str, list[int]] = {f"{h:.1f}s": [] for h in horizons}
    track_count_by_role = Counter()

    sources = [("r6", r6_kf, r6_man), ("r7", r7_kf, r7_man)]
    for tag, kfd, man in sources:
        for stem, vs in sorted(kfd.get("videos", {}).items()):
            m = man.get(stem)
            if not m:
                continue
            fps = float(m.get("fps") or 30.0)
            if not (5.0 <= fps <= 120.0):
                fps = 30.0
            step = max(1, round(fps / 10.0))
            for tr in vs.get("tracks") or []:
                role = tr.get("role")
                if role not in ("distress_pos", "normal_swim_neg"):
                    continue
                kfs = tr.get("keyframes") or []
                if len(kfs) < 2:
                    continue
                dense = interpolate_track_boxes(kfs, fps=fps, step=step)
                if len(dense) < 16:
                    continue
                track_count_by_role[role] += 1
                lbl = 1 if role == "distress_pos" else 0
                ts = np.array([d[1] for d in dense], dtype=np.float64)
                boxes = np.array([d[2] for d in dense], dtype=np.float64)
                cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
                cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
                bw = np.maximum(boxes[:, 2] - boxes[:, 0], 1e-4)
                bh = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-4)
                bsize = np.sqrt(bw * bh)

                for h in horizons:
                    hkey = f"{h:.1f}s"
                    n_step = int(round(h * fps / step))
                    if len(dense) < n_step:
                        continue
                    stride = max(8, n_step // 2)
                    for s in range(0, len(dense) - n_step + 1, stride):
                        e = s + n_step
                        med_b = float(np.median(bsize[s:e]))
                        if med_b < 1e-4:
                            continue
                        px = cx[s:e]
                        py = cy[s:e]
                        net_d = float(math.hypot(px[-1] - px[0], py[-1] - py[0]))
                        step_d = np.hypot(np.diff(px), np.diff(py))
                        path_d = float(step_d.sum())
                        net_body = net_d / med_b
                        path_body = path_d / med_b
                        straight = net_d / max(path_d, 1e-4)
                        mx, my = float(px.mean()), float(py.mean())
                        conf_r = float(np.max(np.hypot(px - mx, py - my))) / med_b
                        # Higher score = more likely drowning (smaller net disp / confinement / straightness)
                        labels_by_h[hkey].append(lbl)
                        metrics_by_h[hkey]["net_disp_body"].append(net_body)
                        metrics_by_h[hkey]["path_body"].append(path_body)
                        metrics_by_h[hkey]["straightness"].append(straight)
                        metrics_by_h[hkey]["confinement_radius"].append(conf_r)

    summary = {"tracks_used": dict(track_count_by_role), "by_horizon": {}}
    for h in horizons:
        hkey = f"{h:.1f}s"
        y = np.array(labels_by_h[hkey], dtype=int)
        if len(y) == 0 or y.min() == y.max():
            continue
        h_res = {"segments": int(len(y)), "pos_segments": int((y == 1).sum()), "neg_segments": int((y == 0).sum()), "features": {}}
        for fname in ("net_disp_body", "path_body", "straightness", "confinement_radius"):
            vals = np.array(metrics_by_h[hkey][fname], dtype=np.float64)
            # Invert score (-vals) because smaller displacement/straightness indicates distress
            auc_inv = roc_auc_binary(y, -vals)
            pos_v = vals[y == 1]
            neg_v = vals[y == 0]
            h_res["features"][fname] = {
                "auroc_smaller_is_drown": auc_inv,
                "pos_median": round(float(np.median(pos_v)), 3),
                "pos_iqr": [round(float(np.percentile(pos_v, 25)), 3), round(float(np.percentile(pos_v, 75)), 3)],
                "neg_median": round(float(np.median(neg_v)), 3),
                "neg_iqr": [round(float(np.percentile(neg_v, 25)), 3), round(float(np.percentile(neg_v, 75)), 3)],
            }
        summary["by_horizon"][hkey] = h_res
    return summary


def main() -> None:
    r6_kf = json.loads((R6 / "keyframes_r6.json").read_text(encoding="utf-8"))
    r7_kf = json.loads((R7 / "keyframes_r7.json").read_text(encoding="utf-8"))
    r6_man = {m["stem"]: m for m in json.loads((R6_ACQ / "manifest.json").read_text(encoding="utf-8"))}
    r7_man = {m["stem"]: m for m in json.loads((R7_ACQ / "manifest.json").read_text(encoding="utf-8"))}

    tcn = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    ds_sum = json.loads((SUP / "dataset_summary.json").read_text(encoding="utf-8"))
    split_r7 = json.loads((SUP / "r1_r7_balanced_splits.json").read_text(encoding="utf-8"))

    # Water-condition breakdown R1-R6 vs R1-R7
    wc_r6: dict[str, Counter] = defaultdict(Counter)
    wc_r7: dict[str, Counter] = defaultdict(Counter)
    for g, v, lbl in zip(tcn["groups"], tcn["views"], tcn["y"].tolist()):
        wc = _water_condition_r7(str(g), str(v))
        wc_r7[wc][f"y{int(lbl)}"] += 1
        if not str(g).startswith("user_batch_r7:"):
            wc_r6[wc][f"y{int(lbl)}"] += 1

    print("1/4 Checking annotation quality & dhash...", flush=True)
    ann_q = _annotation_quality(r7_kf, r7_man)
    dhash_ub10_ud02 = _dhash_compare(r7_man["ub7_10"]["path"], r6_man["ud_02"]["path"])

    print("2/4 Running zero-shot dual_v8 evaluation on R7...", flush=True)
    v8_zs = _eval_v8_zeroshot_on_r7(tcn, sem)

    print("3/4 Running zero-shot YOLO recall comparison on R7...", flush=True)
    yolo_zs = _eval_yolo_zeroshot_on_r7(r7_man)

    print("4/4 Testing User Idea #1 (long-horizon displacement/confinement) on R6+R7...", flush=True)
    idea1 = _idea1_long_horizon_ablation(r6_kf, r6_man, r7_kf, r7_man)

    audit = {
        "schema_version": "r7_quality_audit_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "annotation_quality": ann_q,
        "ub7_10_vs_ud_02_dhash": dhash_ub10_ud02,
        "dataset_summary_r1_r7": {
            "aligned_windows": ds_sum["aligned_windows"],
            "unique_videos": ds_sum["unique_videos"],
            "unique_groups": ds_sum["unique_groups"],
            "positive_windows": ds_sum["positive_windows"],
            "negative_windows": ds_sum["negative_windows"],
            "r6_windows": ds_sum.get("r6_user_drowning_windows"),
            "r7_windows": ds_sum.get("r7_user_batch_windows"),
            "by_role": ds_sum["by_role"],
            "balanced_count": split_r7["balanced_count"],
            "balanced_pos": split_r7["balanced_pos"],
            "balanced_neg": split_r7["balanced_neg"],
            "max_train_group_share": split_r7["five_fold_balance_capped"]["max_train_group_share"],
            "meets_15pct_rule": split_r7["five_fold_balance_capped"]["meets_15pct_rule"],
        },
        "water_condition_before_after": {
            wc: {"r1_r6": dict(wc_r6[wc]), "r1_r7": dict(wc_r7[wc])}
            for wc in sorted(set(wc_r6) | set(wc_r7))
        },
        "zeroshot_dual_v8_on_r7": v8_zs,
        "zeroshot_yolo_on_r7": yolo_zs,
        "idea1_long_horizon_ablation_r6_r7": idea1,
    }
    out_p = R7 / "quality_audit.json"
    out_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_p}")
    print(json.dumps({
        "dataset_r1_r7": audit["dataset_summary_r1_r7"],
        "water_condition": audit["water_condition_before_after"],
        "v8_zeroshot_headline": {
            k: v8_zs[k] for k in ("v8_tcn_raw", "v8_sem_raw", "v8_joint_70_30_raw")
        },
        "idea1_auroc_by_horizon": {
            hk: {fn: fd["auroc_smaller_is_drown"] for fn, fd in hv["features"].items()}
            for hk, hv in idea1["by_horizon"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
