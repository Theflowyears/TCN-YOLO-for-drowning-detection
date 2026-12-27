"""Phase 4 IEEE TIM Metrology, Calibration Uncertainty & Cascaded Efficiency Analysis.

Reuses strictly frozen V10 fold_0..4 checkpoints, Balanced-1208 split, and Phase 1 profiling JSON.
No retraining, no edits to default configs or prior experiment JSONs.
Writes: outputs/experiments/dual_v10/tim_paper/phase4_metrology_cascade_report.json
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import DualPolicy, CrossVerifyPolicy, associate, decide, fuse
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from scripts.v10_eval_r6_r8_long_videos import ROSTER, build_video_specs
from scripts.v10_train_and_ablate import infer_water_condition_v10
from scripts.v4_oof_calibration_and_ablation import _sigmoid
from scripts.v4_train_and_eval_cross_verify import SUP, binary_metrics
from scripts.v9_train_and_ablate import water_adaptive_tcn_weight

V10 = ROOT / "outputs/experiments/dual_v10"
TIM = V10 / "tim_paper"
OOF_FOLDS = V10 / "oof_folds"
CACHE = V10 / "r6_r8_e2e/caches"
OUT_JSON = TIM / "phase4_metrology_cascade_report.json"


def _calibration_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    """Compute ECE, MCE, Brier score, NLL, and per-bin reliability diagram coordinates."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins = []
    n = len(y)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"bin": i, "lo": round(lo, 2), "hi": round(hi, 2), "count": 0, "conf": None, "acc": None, "gap": None})
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        gap = abs(acc - conf)
        ece += (cnt / n) * gap
        mce = max(mce, gap)
        bins.append({"bin": i, "lo": round(lo, 2), "hi": round(hi, 2), "count": cnt, "conf": round(conf, 4), "acc": round(acc, 4), "gap": round(gap, 4)})
    return {
        "n": int(n),
        "ece": round(ece, 5),
        "mce": round(mce, 5),
        "brier": round(brier, 5),
        "nll": round(nll, 5),
        "bins": bins,
    }


def _box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def _find_best_tracks() -> dict:
    """Identify GT-matched victim tracks (ud_04, ud_09) and primary real swimmer tracks (ub7_07, ub8_06)."""
    specs = {s["stem"]: s for s in build_video_specs()}
    pol = DualPolicy()
    cv = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                           normal_damping=0.55, passive_guard=True, semantic_person_fallback=False)
    sp = SubmersionPolicy()
    out: dict[str, dict] = {}
    for stem in ("ud_04", "ud_09", "ub7_07", "ub8_06"):
        s = specs[stem]
        md = enrich_evidence_with_confinement([json.loads((CACHE / f"{stem}_motion.json").read_text(encoding="utf-8"))])[0]
        sd = json.loads((CACHE / f"{stem}_semantic.json").read_text(encoding="utf-8"))
        res = decide(associate(md["evidence"], sd["evidence"]), float(s["fps"]), int(s["frame_count"]), pol,
                     vessel_context=True, cross_verify=cv, confinement_aware=True, submersion=sp,
                     water_adaptive=True, decouple_fast_review=True, passive_dual_confirm=True)
        obs = res["observations"]
        if not s["is_pure_negative"]:
            # Score every A: track by IoU>=0.30 hit count against GT span targets
            gt_span = s["events"][0]
            gt_tgts = s["event_targets"][0]
            hit_counts: dict[str, int] = {}
            obs_counts: dict[str, int] = {}
            max_iou: dict[str, float] = {}
            b_partners: dict[str, dict[str, int]] = {}
            for o in obs:
                tid = o["track"]
                if not tid.startswith("A:"):
                    continue
                obs_counts[tid] = obs_counts.get(tid, 0) + 1
                f = int(o["frame"])
                if gt_span[0] <= f <= gt_span[1] and o.get("box"):
                    best = max((_box_iou(o["box"], t[1]) for t in gt_tgts if abs(t[0] - f) <= 15), default=0.0)
                    max_iou[tid] = max(max_iou.get(tid, 0.0), best)
                    if best >= 0.30:
                        hit_counts[tid] = hit_counts.get(tid, 0) + 1
                bp = o.get("paired_b_track") or o.get("b_track")
                if bp:
                    b_partners.setdefault(tid, {})[bp] = b_partners.get(tid, {}).get(bp, 0) + 1
            # Also check Red events with IoU>=0.30
            red_ev_hits = []
            for e in res["events"]:
                if e["level"] == "red" and e["track"].startswith("A:"):
                    f = int(e["frame"])
                    if gt_span[0] <= f <= gt_span[1] and e.get("box"):
                        bi = max((_box_iou(e["box"], t[1]) for t in gt_tgts if abs(t[0] - f) <= 15), default=0.0)
                        if bi >= 0.30:
                            red_ev_hits.append({"track": e["track"], "time_s": round(f / float(s["fps"]), 2), "reason": e.get("reason"), "iou": round(bi, 3)})
            top_tracks = sorted(hit_counts.items(), key=lambda kv: (kv[1], obs_counts.get(kv[0], 0)), reverse=True)[:5]
            chosen = top_tracks[0][0] if top_tracks else max(obs_counts, key=lambda k: obs_counts[k])
            # Also check which track emitted the actual Red alert
            if red_ev_hits:
                chosen = red_ev_hits[0]["track"]
            t_obs = [o for o in obs if o["track"] == chosen]
            m_vals = [float(o.get("action") or 0.0) for o in t_obs]
            s_vals = [float(o.get("semantic") or 0.0) for o in t_obs]
            out[stem] = {
                "kind": "positive",
                "chosen_track": chosen,
                "n_obs": len(t_obs),
                "time_span_s": [round(float(t_obs[0]["time"]), 2), round(float(t_obs[-1]["time"]), 2)] if t_obs else [],
                "mean_motion": round(float(np.mean(m_vals)), 4) if m_vals else 0.0,
                "max_motion": round(float(np.max(m_vals)), 4) if m_vals else 0.0,
                "mean_semantic": round(float(np.mean(s_vals)), 4) if s_vals else 0.0,
                "max_semantic": round(float(np.max(s_vals)), 4) if s_vals else 0.0,
                "red_hits_iou": red_ev_hits,
                "top_gt_tracks": [{"track": k, "gt_hits": v, "n_obs": obs_counts[k], "max_iou": round(max_iou.get(k, 0.0), 3)} for k, v in top_tracks],
            }
        else:
            # Real swimmer track: exclude tiny far-bank spots (median area >= 0.002), pick longest track
            by_t: dict[str, list[dict]] = {}
            for o in obs:
                if o["track"].startswith("A:") and o.get("box"):
                    by_t.setdefault(o["track"], []).append(o)
            cands = []
            for tid, lst in by_t.items():
                if len(lst) < 30:
                    continue
                areas = [(x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]) for x in lst]
                med_a = float(np.median(areas))
                if med_a < 0.002:
                    continue
                red_cnt = sum(1 for e in res["events"] if e["level"] == "red" and e["track"] == tid)
                cands.append((tid, len(lst), med_a, red_cnt, float(np.mean([float(x.get("action") or 0.0) for x in lst])), float(np.mean([float(x.get("risk") or 0.0) for x in lst]))))
            cands.sort(key=lambda r: (r[1], r[2]), reverse=True)
            chosen = cands[0][0]
            out[stem] = {
                "kind": "pure_negative",
                "chosen_track": chosen,
                "n_obs": cands[0][1],
                "median_area_frac": round(cands[0][2], 5),
                "red_alerts": cands[0][3],
                "mean_motion": round(cands[0][4], 4),
                "mean_risk": round(cands[0][5], 4),
                "top_swimmers": [{"track": r[0], "n_obs": r[1], "med_area": round(r[2], 5), "reds": r[3]} for r in cands[:5]],
            }
    return out


def _cascade_efficiency(p1: dict) -> dict:
    """Compute exact latency/GFLOPs across duty cycles rho for 3 architectures using measured Phase-1 numbers."""
    mods = {m["module"]: m for m in p1["complexity_profiling"]["modules"]}
    y26_1 = mods["YOLO26m_WiSEFT_640_single"]
    y26_5 = mods["YOLO26m_WiSEFT_640_tiled5"]
    y11_r = mods["YOLO11s_ReviewFT_384_roi"]
    tcn = mods["MotionTCN_3seed_Ensemble"]
    anom = mods["NormalSwimAnomalyModel"]
    yv8_1 = mods["YOLOv8m_SemanticDet_640"]
    yv8_5 = mods["YOLOv8m_SemanticDet_640_tiled5"]
    enc3d = mods["Swin3D_T_dual_plus_R2P1D18_16f"]

    rhos = [0.05, 0.10, 0.20, 0.30, 0.50, 0.784, 1.00]
    scenarios = {}
    for sname, y26, yv8, nt, roi_frac in [
        ("single640_sparse_Nt1", y26_1, yv8_1, 1.0, 0.25),
        ("single640_typical_Nt3", y26_1, yv8_1, 3.0, 0.25),
        ("tiled5_sparse_Nt1", y26_5, yv8_5, 1.0, 0.25),
        ("tiled5_typical_Nt2", y26_5, yv8_5, 2.0, 0.25),
        ("tiled5_stress_Nt5.443", y26_5, yv8_5, 5.443, 0.25),
    ]:
        rows = []
        for rho in rhos:
            # 1. Semantic-Only Always-On (E5): YOLOv8m + 3-D encoder on ALL tracks every 10 Hz step
            sem_ms = yv8["mean_ms"] + nt * enc3d["mean_ms"]
            sem_gf = yv8["gflops"] + nt * enc3d["gflops"]

            # 2. Fault-Tolerant Dual-Detector (Independent A+B, Track-Gated B)
            dual_ms = y26["mean_ms"] + yv8["mean_ms"] + nt * (tcn["mean_ms"] + anom["mean_ms"] + roi_frac * y11_r["mean_ms"] + rho * enc3d["mean_ms"])
            dual_gf = y26["gflops"] + yv8["gflops"] + nt * (tcn["gflops"] + anom["gflops"] + roi_frac * y11_r["gflops"] + rho * enc3d["gflops"])

            # 3. Single-Detector Cascaded Dual-Branch (Shared WiSE-FT YOLO26m + always-on TCN/Norm + rho-gated 3-D)
            casc_ms = y26["mean_ms"] + nt * (tcn["mean_ms"] + anom["mean_ms"] + roi_frac * y11_r["mean_ms"] + rho * enc3d["mean_ms"])
            casc_gf = y26["gflops"] + nt * (tcn["gflops"] + anom["gflops"] + roi_frac * y11_r["gflops"] + rho * enc3d["gflops"])

            rows.append({
                "rho": rho,
                "sem_always_ms": round(sem_ms, 2),
                "sem_always_hz": round(1000.0 / sem_ms, 2),
                "sem_always_gf": round(sem_gf, 2),
                "dual_indep_ms": round(dual_ms, 2),
                "dual_indep_hz": round(1000.0 / dual_ms, 2),
                "dual_indep_gf": round(dual_gf, 2),
                "cascaded_ms": round(casc_ms, 2),
                "cascaded_hz": round(1000.0 / casc_ms, 2),
                "cascaded_gf": round(casc_gf, 2),
                "cascaded_speedup_vs_sem_ms": round(sem_ms / casc_ms, 2),
                "cascaded_gf_ratio_vs_sem": round(sem_gf / casc_gf, 2),
            })
        scenarios[sname] = rows
    # Also include empty-water (N_t = 0) operating point
    empty = {
        "single640": {
            "sem_always_ms": round(yv8_1["mean_ms"], 2), "sem_always_gf": round(yv8_1["gflops"], 2),
            "cascaded_ms": round(y26_1["mean_ms"], 2), "cascaded_gf": round(y26_1["gflops"], 2),
            "dual_indep_ms": round(y26_1["mean_ms"] + yv8_1["mean_ms"], 2),
        },
        "tiled5": {
            "sem_always_ms": round(yv8_5["mean_ms"], 2), "sem_always_gf": round(yv8_5["gflops"], 2),
            "cascaded_ms": round(y26_5["mean_ms"], 2), "cascaded_gf": round(y26_5["gflops"], 2),
            "dual_indep_ms": round(y26_5["mean_ms"] + yv8_5["mean_ms"], 2),
        },
    }
    return {"scenarios": scenarios, "empty_water": empty}


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 4 Metrology & Cascade Analysis (device={device}) ===", flush=True)

    oof_rep = json.loads((V10 / "oof_report.json").read_text(encoding="utf-8"))
    p1 = json.loads((TIM / "phase1_report.json").read_text(encoding="utf-8"))
    platt_tcn = tuple(oof_rep["calibrations_continuous_oof"]["V10_TCN_platt"])
    platt_sem = tuple(oof_rep["calibrations_continuous_oof"]["V10_Semantic_platt"])

    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r8_balanced_splits.json").read_text(encoding="utf-8"))

    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_np = tcn_data["y"].long().numpy()
    x_sem_all = sem_data["X"].float()
    groups_all = [str(g) for g in tcn_data["groups"]]
    views_all = [str(v) for v in tcn_data["views"]]
    water_all = [infer_water_condition_v10(g, v) for g, v in zip(groups_all, views_all)]
    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    folds = np.array([int(splits["fold_of_group"][g]) for g in groups_all], dtype=np.int64)
    n = len(y_np)

    # 1. Exact OOF logits from saved fold_0..4 checkpoints
    d_tcn = np.zeros(n, dtype=np.float32)
    d_sem = np.zeros(n, dtype=np.float32)
    for k in range(5):
        va = np.where(folds == k)[0]
        fdir = OOF_FOLDS / f"fold_{k}"
        t_mod, _ = load_tcn_checkpoint(fdir / "motion_tcn_surface.pth", device=device)
        s_mod, _ = load_tcn_checkpoint(fdir / "semantic.pth", device=device)
        with torch.no_grad():
            wl, _ = t_mod(x_all[va].to(device), m_all[va].to(device))
            d_tcn[va] = (wl[:, 1] - wl[:, 0]).cpu().numpy()
            sl, _ = s_mod(x_sem_all[va].unsqueeze(1).to(device))
            d_sem[va] = (sl[:, 1] - sl[:, 0]).cpu().numpy()
        print(f"  [OOF fold {k}] va={len(va)} scored", flush=True)

    sig_v = np.vectorize(_sigmoid)
    p_tcn_raw = sig_v(d_tcn).astype(np.float32)
    p_tcn_cal = sig_v(platt_tcn[0] * d_tcn + platt_tcn[1]).astype(np.float32)
    p_sem_raw = sig_v(d_sem).astype(np.float32)
    p_sem_cal = sig_v(platt_sem[0] * d_sem + platt_sem[1]).astype(np.float32)
    w_adapt = water_adaptive_tcn_weight(x_all.numpy())
    p_j70_raw = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_tcn_raw, p_sem_raw)], dtype=np.float32)
    p_j70_cal = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_tcn_cal, p_sem_cal)], dtype=np.float32)
    p_jad_raw = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(p_tcn_raw, p_sem_raw, w_adapt)], dtype=np.float32)
    p_jad_cal = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(p_tcn_cal, p_sem_cal, w_adapt)], dtype=np.float32)

    # Parity verification against frozen oof_report.json
    parity = {}
    for name, arr, ref_key in [
        ("TCN_cal", p_tcn_cal, "V10_TCN_cal"),
        ("Semantic_cal", p_sem_cal, "V10_Semantic_cal"),
        ("Joint_70_30_cal", p_j70_cal, "V10_Joint_70_30_cal"),
        ("Joint_water_adaptive_cal", p_jad_cal, "V10_Joint_water_adaptive_cal"),
    ]:
        got = binary_metrics(y_np[sel_idx], arr[sel_idx])["roc_auc"]
        ref = oof_rep["oof_balanced"][ref_key]["roc_auc"]
        parity[name] = {"reproduced": got, "oof_report": ref, "diff": round(got - ref, 5)}
        print(f"  [parity] {name:26s} got={got:.4f} ref={ref:.4f} diff={got-ref:+.5f}", flush=True)

    # 2. Calibration metrology (Balanced-1208)
    yb = y_np[sel_idx]
    calibration = {
        "TCN_raw": _calibration_metrics(yb, p_tcn_raw[sel_idx]),
        "TCN_cal": _calibration_metrics(yb, p_tcn_cal[sel_idx]),
        "Semantic_raw": _calibration_metrics(yb, p_sem_raw[sel_idx]),
        "Semantic_cal": _calibration_metrics(yb, p_sem_cal[sel_idx]),
        "Joint_70_30_raw": _calibration_metrics(yb, p_j70_raw[sel_idx]),
        "Joint_70_30_cal": _calibration_metrics(yb, p_j70_cal[sel_idx]),
        "Joint_Adaptive_raw": _calibration_metrics(yb, p_jad_raw[sel_idx]),
        "Joint_Adaptive_cal": _calibration_metrics(yb, p_jad_cal[sel_idx]),
        "platt_params": {"TCN": list(platt_tcn), "Semantic": list(platt_sem)},
    }

    # 3. Physical Wave-Clutter (ch10) & Target Spatial Scale (ch1 -> px) Uncertainty Stratification
    x_np = x_all.numpy()
    m_np = m_all.numpy().astype(np.float64)
    denom = np.maximum(m_np.sum(axis=1), 1.0)
    u_wave = (np.maximum(x_np[:, :, 10], 0.0) * m_np).sum(axis=1) / denom
    ch1_mean = (np.maximum(x_np[:, :, 1], 0.0) * m_np).sum(axis=1) / denom
    size_px = np.expm1(np.clip(ch1_mean * 8.0, 0.0, 8.0))

    # Terciles on Balanced-1208 for wave clutter
    uw_b = u_wave[sel_idx]
    q33, q67 = float(np.quantile(uw_b, 1 / 3)), float(np.quantile(uw_b, 2 / 3))
    wave_strata = {}
    for label, cond in [
        ("Calm", uw_b <= q33),
        ("Moderate", (uw_b > q33) & (uw_b <= q67)),
        ("Rough", uw_b > q67),
    ]:
        idx = sel_idx[cond]
        wave_strata[label] = {
            "count": int(len(idx)),
            "pos": int((y_np[idx] == 1).sum()),
            "neg": int((y_np[idx] == 0).sum()),
            "u_wave_range": [round(float(u_wave[idx].min()), 4), round(float(u_wave[idx].max()), 4)],
            "mean_w_tcn": round(float(w_adapt[idx].mean()), 4),
            "TCN_cal": {"auroc": binary_metrics(y_np[idx], p_tcn_cal[idx])["roc_auc"],
                        "bal_acc": binary_metrics(y_np[idx], p_tcn_cal[idx])["thr_50"]["balanced_accuracy"],
                        "brier": round(float(np.mean((p_tcn_cal[idx] - y_np[idx]) ** 2)), 4)},
            "Semantic_cal": {"auroc": binary_metrics(y_np[idx], p_sem_cal[idx])["roc_auc"],
                             "bal_acc": binary_metrics(y_np[idx], p_sem_cal[idx])["thr_50"]["balanced_accuracy"],
                             "brier": round(float(np.mean((p_sem_cal[idx] - y_np[idx]) ** 2)), 4)},
            "Joint_Adaptive_cal": {"auroc": binary_metrics(y_np[idx], p_jad_cal[idx])["roc_auc"],
                                   "bal_acc": binary_metrics(y_np[idx], p_jad_cal[idx])["thr_50"]["balanced_accuracy"],
                                   "brier": round(float(np.mean((p_jad_cal[idx] - y_np[idx]) ** 2)), 4)},
        }

    # Spatial scale terciles (physical px range clearly reported)
    sz_b = size_px[sel_idx]
    sq33, sq67 = float(np.quantile(sz_b, 1 / 3)), float(np.quantile(sz_b, 2 / 3))
    scale_strata = {}
    for label, cond in [
        ("Small", sz_b <= sq33),
        ("Medium", (sz_b > sq33) & (sz_b <= sq67)),
        ("Large", sz_b > sq67),
    ]:
        idx = sel_idx[cond]
        scale_strata[label] = {
            "count": int(len(idx)),
            "pos": int((y_np[idx] == 1).sum()),
            "neg": int((y_np[idx] == 0).sum()),
            "size_px_range": [round(float(size_px[idx].min()), 1), round(float(size_px[idx].max()), 1)],
            "TCN_cal": {"auroc": binary_metrics(y_np[idx], p_tcn_cal[idx])["roc_auc"],
                        "bal_acc": binary_metrics(y_np[idx], p_tcn_cal[idx])["thr_50"]["balanced_accuracy"]},
            "Semantic_cal": {"auroc": binary_metrics(y_np[idx], p_sem_cal[idx])["roc_auc"],
                             "bal_acc": binary_metrics(y_np[idx], p_sem_cal[idx])["thr_50"]["balanced_accuracy"]},
            "Joint_Adaptive_cal": {"auroc": binary_metrics(y_np[idx], p_jad_cal[idx])["roc_auc"],
                                   "bal_acc": binary_metrics(y_np[idx], p_jad_cal[idx])["thr_50"]["balanced_accuracy"]},
        }

    # 4. 13-video water condition breakdown & best target tracks for Fig. 6
    lv_water: dict[str, list[str]] = {}
    for stem, rname, *_rest in ROSTER:
        prefix = "user_drowning:" if rname == "R6" else ("user_batch_r7:" if rname == "R7" else "user_normal_r8:")
        wc = infer_water_condition_v10(f"{prefix}{stem}", "surface")
        lv_water.setdefault(wc, []).append(stem)

    fig6_tracks = _find_best_tracks()
    cascade = _cascade_efficiency(p1)

    report = {
        "schema_version": "tim_phase4_metrology_cascade_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "oof_parity_check": parity,
        "calibration_balanced_1208": calibration,
        "wave_clutter_terciles": {"q33": round(q33, 4), "q67": round(q67, 4), "strata": wave_strata},
        "spatial_scale_terciles": {"q33_px": round(sq33, 1), "q67_px": round(sq67, 1), "strata": scale_strata},
        "long_video_water_distribution": lv_water,
        "fig6_target_tracks": fig6_tracks,
        "cascaded_efficiency": cascade,
        "e5_complete_rows": {
            "semantic_only_s095_v10": [r for r in p1["e5_operating_curve"] if r["votes"] == 10 and abs(r["solo"] - 0.95) < 1e-6][0],
            "semantic_plus_mhca_s093_v10": [r for r in p1["e5_plus_confinement_curve"] if r["votes"] == 10 and abs(r["solo"] - 0.93) < 1e-6][0],
        },
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== Calibration Summary (Balanced-1208) ===")
    for k in ("TCN_raw", "TCN_cal", "Semantic_raw", "Semantic_cal", "Joint_70_30_cal", "Joint_Adaptive_raw", "Joint_Adaptive_cal"):
        c = calibration[k]
        print(f"  {k:20s} ECE={c['ece']:.4f} MCE={c['mce']:.4f} Brier={c['brier']:.4f} NLL={c['nll']:.4f}")
    print("\n=== Wave Clutter Terciles ===")
    for k, v in wave_strata.items():
        print(f"  {k:9s} n={v['count']} u_wave={v['u_wave_range']} w_tcn={v['mean_w_tcn']:.3f} | TCN={v['TCN_cal']['auroc']:.4f} Sem={v['Semantic_cal']['auroc']:.4f} Adp={v['Joint_Adaptive_cal']['auroc']:.4f}")
    print("\n=== Spatial Scale Terciles ===")
    for k, v in scale_strata.items():
        print(f"  {k:9s} n={v['count']} px={v['size_px_range']} | TCN={v['TCN_cal']['auroc']:.4f} Sem={v['Semantic_cal']['auroc']:.4f} Adp={v['Joint_Adaptive_cal']['auroc']:.4f}")
    print("\n=== 13-Video Water Condition Taxonomy ===", lv_water)
    print("\n=== Fig. 6 Target Tracks ===")
    for st, info in fig6_tracks.items():
        print(f"  {st}: {info}")
    print("\n=== Cascaded Dual vs Always-On Semantic (single640_Nt1 rho=0.10 & tiled5_Nt2 rho=0.10) ===")
    for sname in ("single640_sparse_Nt1", "tiled5_typical_Nt2", "tiled5_stress_Nt5.443"):
        r10 = [r for r in cascade["scenarios"][sname] if r["rho"] == 0.10][0]
        print(f"  {sname:22s} rho=0.10 | Sem={r10['sem_always_ms']}ms ({r10['sem_always_gf']}GF) vs Casc={r10['cascaded_ms']}ms ({r10['cascaded_gf']}GF) -> {r10['cascaded_speedup_vs_sem_ms']}x ms / {r10['cascaded_gf_ratio_vs_sem']}x GF")
    print(f"Saved {OUT_JSON} in {report['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
