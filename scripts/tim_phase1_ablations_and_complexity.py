"""IEEE TIM Phase 1:
  1. E5_semantic_only operating-point sweep + E5_semantic_plus_confinement ablation (vs E7)
  2. Event-Triggered (A-gated) B-branch compute savings & zero-regression verification
  3. Parameter sensitivity sweeps (OOF fusion weights, strong_prog, newborn age, SubmersionWatchdog timers)
  4. Exact thop Params/GFLOPs & CUDA latency/VRAM profiling (Always-On vs Event-Triggered)

Writes outputs/experiments/dual_v10/tim_paper/phase1_report.json.
Does NOT modify configs/dual_v2.json, dual.py, or prior experiment outputs.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch
from thop import profile as thop_profile
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.evaluation.graded import measure
from drone_rescue.inference.dual import (
    CrossVerifyPolicy,
    DualPolicy,
    associate,
    cross_verify_motion,
    decide,
    fuse,
)
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import TrackConfinementTracker, enrich_evidence_with_confinement
from drone_rescue.temporal.normality import load_normality_checkpoint
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.temporal.video_clip import Swin3DMultiScaleEncoder
from drone_rescue.tracking.geometry import centroid, iou
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.v10_eval_r6_r8_long_videos import build_video_specs
from scripts.v4_oof_calibration_and_ablation import _sigmoid, compact_branch
from scripts.v4_train_and_eval_cross_verify import SEM_DET, SUP, binary_metrics

V9_DIR = ROOT / "outputs/experiments/dual_v9"
V10_DIR = ROOT / "outputs/experiments/dual_v10"
E2E_DIR = V10_DIR / "r6_r8_e2e"
CACHE_DIR = E2E_DIR / "caches"
OOF_DIR = V10_DIR / "oof_folds"
OUT_DIR = V10_DIR / "tim_paper"

WISEFT_DET = V9_DIR / "yolo_upgrade/best_wiseft.pt"
REVIEW_DET = V10_DIR / "yolo11s_review_ft/best_review.pt"
NORM_P = V10_DIR / "normality_v10.pth"
SURF_P = V10_DIR / "motion_tcn_v10_surface.pth"


def _split_submersion(res: dict) -> tuple[dict, list[dict]]:
    sr = {"submersion_watch", "prolonged_submersion"}
    return {"events": [e for e in res["events"] if e.get("reason") not in sr], "observations": res["observations"]}, [
        e for e in res["events"] if e.get("reason") in sr
    ]


def _score_r6_r8_decisions(specs: list[dict], results_by_stem: dict[str, dict]) -> dict:
    rows_std = []
    subm_neg_y = subm_neg_r = 0
    y_lats: list[float] = []
    r_lats: list[float] = []
    for sp in specs:
        stem = sp["stem"]
        res = results_by_stem[stem]
        clean_g, subm_evs = _split_submersion(res)
        if sp["is_pure_negative"]:
            subm_neg_y += sum(1 for e in subm_evs if e["level"] == "yellow")
            subm_neg_r += sum(1 for e in subm_evs if e["level"] == "red")
        row_std = {
            "video_sha256": sp["video_sha256"],
            "start_frame": sp["start_frame"],
            "end_frame": sp["end_frame"],
            "fps": float(sp["fps"]),
            "frame_count": int(sp["frame_count"]),
            "events": sp["events"],
            "event_targets": sp["event_targets"],
            "group": sp["source_group"],
            "tier": sp["tier"],
            "is_pure_negative": sp["is_pure_negative"],
            "graded": clean_g,
        }
        rows_std.append(row_std)
        my = measure([row_std], "yellow")
        mr = measure([row_std], "red")
        for v in my["matched_indices"].values():
            y_lats.append(float(v))
        for v in mr["matched_indices"].values():
            r_lats.append(float(v))

    t1 = [r for r in rows_std if r["tier"] == "double_unseen"]
    neg = [r for r in rows_std if r["is_pure_negative"]]
    ov = compact_branch({"yellow": measure(rows_std, "yellow"), "red": measure(rows_std, "red")})
    t1m = compact_branch({"yellow": measure(t1, "yellow"), "red": measure(t1, "red")})
    neg_y = measure(neg, "yellow")
    neg_r = measure(neg, "red")
    return {
        "overall_yellow_hits": ov["yellow"]["hits"],
        "overall_yellow_events": ov["yellow"]["events"],
        "overall_yellow_fa": ov["yellow"]["false_alerts"],
        "overall_yellow_fa_per_min": ov["yellow"]["false_per_minute"],
        "overall_red_hits": ov["red"]["hits"],
        "overall_red_events": ov["red"]["events"],
        "overall_red_recall": ov["red"]["recall"],
        "overall_red_fa": ov["red"]["false_alerts"],
        "overall_red_fa_per_min": ov["red"]["false_per_minute"],
        "tier1_red_hits": t1m["red"]["hits"],
        "tier1_red_events": t1m["red"]["events"],
        "tier1_red_fa": t1m["red"]["false_alerts"],
        "tier1_red_fa_per_min": t1m["red"]["false_per_minute"],
        "pure_neg_yellow_fa": neg_y["false_alerts"],
        "pure_neg_yellow_fa_per_min": round(neg_y["false_per_minute"], 3),
        "pure_neg_red_fa": neg_r["false_alerts"],
        "pure_neg_red_fa_per_min": round(neg_r["false_per_minute"], 3),
        "pure_neg_subm_y": subm_neg_y,
        "pure_neg_subm_r": subm_neg_r,
        "median_yellow_latency_s": round(float(statistics.median(y_lats)), 2) if y_lats else None,
        "median_red_latency_s": round(float(statistics.median(r_lats)), 2) if r_lats else None,
    }


def _enrich_semantic_with_confinement(s_by_stem: dict[str, dict]) -> dict[str, dict]:
    out = {}
    for stem, sd in s_by_stem.items():
        trk = TrackConfinementTracker()
        new_ev = []
        for o in sd["evidence"]:
            info = trk.update(str(o["track"]), float(o["time"]), o["box"])
            item = dict(o)
            nd = info["net_disp_body"] or 0.0
            st = info["straightness"] or 0.0
            strong = info["is_progressing_swimmer"] and nd >= 1.8 and st >= 0.80
            if info["is_progressing_swimmer"] and (item["action"] < 0.90 or strong):
                item["action"] = float(item["action"]) * 0.75
                item["risk"] = float(item["risk"]) * 0.75
                item["sem_prog_damped"] = True
            else:
                item["sem_prog_damped"] = False
            item["is_progressing_swimmer"] = info["is_progressing_swimmer"]
            item["is_confined_stationary"] = info["is_confined_stationary"]
            new_ev.append(item)
        out[stem] = {**sd, "evidence": new_ev}
    return out


def _decide_with_prog_params(
    pairs, fps, count, policy, *, cv, disp_thr: float, str_thr: float, min_age_s: float, subm_pol=None
) -> dict:
    """Exact mirror of dual.decide with configurable strong_prog & newborn age for sensitivity sweep ONLY."""
    def _aw(a):
        if a is None or a.get("wave_bg") is None or a.get("excess_flow") is None:
            return policy.weight
        wb = max(0.0, float(a["wave_bg"]))
        ex = max(0.0, float(a["excess_flow"]))
        return 0.72 - 0.12 * min(1.0, max(0.0, (wb - 0.10) / 0.25)) * (wb / (wb + ex + 1e-4))

    from drone_rescue.inference.submersion import SubmersionWatchdog

    states = defaultdict(lambda: {"votes": deque(maxlen=12), "pv": deque(maxlen=25), "fs": None, "last": -math.inf, "last_red": -math.inf, "quiet": None, "level": "tracking", "event": None, "partner": None})
    events, obs = [], []
    wd = SubmersionWatchdog(subm_pol) if (subm_pol is not None and subm_pol.enabled) else None
    fbuf, cur_f = [], None

    def flush(fi):
        if wd is None:
            return
        a_es = [x for x in fbuf if x["track"].startswith("A:")]
        filt = [x for x in fbuf if not (x["track"].startswith("B:") and a_es and any(iou(x["box"], ae["box"]) >= 0.25 or math.dist(centroid(x["box"]), centroid(ae["box"])) <= 0.08 for ae in a_es))]
        events.extend(wd.step(fi, fi / fps, filt))
        fbuf.clear()

    def trans(s, k, f, lv, rsn):
        if lv == "yellow":
            s["event"] = f"{k}@{f}"
        events.append({"frame": f, "track": k, "event": s["event"], "level": lv, "reason": rsn})
        s["level"] = lv
        if lv in ("lost", "cleared"):
            s["level"], s["event"] = "tracking", None
            s["votes"].clear()
            s["pv"].clear()

    for a, b, status, conf in pairs:
        row = a or b
        f = row["frame"]
        t = f / fps
        k = ("A:" if a else "B:") + str(row["track"])
        s = states[k]
        if t - s["last"] > 0.400001:
            if s["event"]:
                trans(s, k, math.floor((s["last"] + 0.4) * fps) + 1, "lost", "lost")
            s["quiet"] = None
            s["fs"] = None
            s["votes"].clear()
            s["pv"].clear()
        if s["fs"] is None:
            s["fs"] = t
        s["last"] = t
        verified = bool(a and a["verified"] and a["reason"] == "supported")
        valid_a = bool(a and a["reason"] not in ("weak_only", "unconfirmed"))
        valid_b = bool(b and b["valid_steps"] >= 8 and b["reason"] == "supported")
        pa_raw = a["risk"] if verified else 0.0
        anom = a.get("anomaly") if a else None
        lm = bool(a.get("low_motion", False)) if a else False
        cf = bool(a.get("is_confined_stationary", False)) if a else False
        pg = bool(a.get("is_progressing_swimmer", False)) if a else False
        cv_r = cross_verify_motion(pa_raw, anom, yellow=policy.yellow, low_motion=lm or cf, cv=cv)
        pa = cv_r["effective_risk"]
        sp_ok = bool(pg and a is not None and (a.get("net_disp_body") or 0.0) >= disp_thr and (a.get("straightness") or 0.0) >= str_thr)
        allow_solo = True
        if pg and (pa_raw < 0.90 or sp_ok):
            pa *= 0.75
            allow_solo = False
        pb = b["action"] if valid_b else 0.0
        wf = _aw(a)
        joint = fuse(pa, pb, wf) if verified and valid_b else (pa if a else pb)
        if cv_r["suppressed_by_normality"]:
            m_y = valid_a and pa >= policy.yellow
        else:
            m_y = valid_a and max(a["action"], pa) >= policy.yellow
        u_a = bool(valid_a and cv_r["force_yellow_review"] and not m_y)
        suspect = m_y or u_a or pb >= policy.yellow
        high = verified and pa >= policy.solo and allow_solo and cv_r["allow_solo_red"]
        fast = verified and valid_b and min(pa, pb) >= 0.75 and joint >= policy.fast and cv_r["allow_fast_red"]
        dec = (a is not None and not verified and a.get("reason") == "unverified_person"
               and a.get("valid_steps", 0) >= 8 and not a.get("ambiguous", False)
               and b is not None and status == "stable" and valid_b and pb >= 0.80)
        obs_risk = joint
        if dec:
            pfr = a["action"] * 0.95
            cvf = cross_verify_motion(pfr, anom, yellow=policy.yellow, low_motion=lm or cf, cv=cv)
            pf = cvf["effective_risk"] * (0.75 if (pg and (pfr < 0.90 or sp_ok)) else 1.0)
            jf = fuse(pf, pb, wf)
            fast = cvf["allow_fast_red"] and min(pf, pb) >= 0.75 and jf >= policy.fast
            obs_risk = jf
        if a and a.get("vessel"):
            fast = False
        partner = b["track"] if b else None
        if partner != s["partner"]:
            s["votes"] = deque(((tm, y, h, False, m) for tm, y, h, _, m in s["votes"]), maxlen=12)
            s["partner"] = partner
        ps = bool(a is not None and a.get("valid_steps", 0) >= 8 and not a.get("ambiguous", False)
                  and a.get("reason") not in ("weak_only", "unconfirmed") and not pg and (lm or cf)
                  and b is not None and status == "stable" and valid_b and pb >= 0.85 and not a.get("vessel"))
        s["votes"].append((t, suspect, high, fast, m_y))
        s["pv"].append((t, ps))
        rec = list(s["votes"])[-5:]
        if s["level"] == "tracking" and suspect and sum(x[1] for x in rec) >= 3:
            trans(s, k, f, "yellow", "anomaly_review" if (u_a and not m_y) else ("motion" if m_y else "video_review"))
        low = (verified or (not a and valid_b)) and not suspect
        s["quiet"] = (t if s["quiet"] is None else s["quiet"]) if low else None
        if s["level"] == "yellow" and s["quiet"] is not None and t - s["quiet"] >= 1.2 - 1e-6:
            trans(s, k, f, "cleared", "reliable_low")
        hs = [x[0] for x in s["votes"] if x[2]]
        qs = [x[0] for x in rec if x[3]]
        pt = [tm for tm, ok in s["pv"] if ok]
        solo = high and len(hs) >= policy.votes and t - hs[0] >= 0.7 - 1e-6
        both = fast and len(qs) >= 4 and t - qs[0] >= 0.3 - 1e-6 and (t - s["fs"] >= min_age_s - 1e-6)
        pr = ps and len(pt) >= policy.votes and t - pt[0] >= 0.7 - 1e-6
        if s["level"] == "yellow" and t - s["last_red"] >= 8 and (solo or both or pr):
            trans(s, k, f, "red", "agreement" if both else ("persistent_motion" if solo else "passive_dual_confirm"))
            s["last_red"] = t
        obs.append({"frame": f, "time": t, "track": k, "box": row["box"], "event": s["event"], "level": s["level"], "risk": obs_risk})
        if wd is not None:
            if cur_f is not None and f != cur_f:
                flush(cur_f)
            cur_f = f
            fbuf.append({"track": k, "box": row["box"], "risk": obs_risk, "action": row["action"],
                         "vessel": bool(a and a.get("vessel")), "is_confined_stationary": cf, "is_progressing_swimmer": pg})
    if wd is not None and cur_f is not None:
        flush(cur_f)
    return {"events": sorted(events, key=lambda x: x["frame"]), "observations": obs}


def _simulate_event_triggered(
    specs: list[dict],
    m_conf: dict[str, dict],
    s_raw: dict[str, dict],
    *,
    act_thr: float = 0.40,
    hold_s: float = 1.5,
    mode: str = "frame",
) -> tuple[dict[str, dict], dict]:
    """Causal A-branch-gated B-branch awakening simulation."""
    tot_frames = awake_frames = tot_b_obs = awake_b_obs = 0
    filtered_s: dict[str, dict] = {}
    for sp in specs:
        stem = sp["stem"]
        md = m_conf[stem]
        sd = s_raw[stem]
        fps = float(md["fps"])
        fc = int(md["frame_count"])
        sample_frames = sorted({int(o["frame"]) for o in md["evidence"]} | {int(o["frame"]) for o in sd["evidence"]})
        if not sample_frames:
            filtered_s[stem] = sd
            continue

        a_by_f: dict[int, list[dict]] = defaultdict(list)
        for o in md["evidence"]:
            a_by_f[int(o["frame"])].append(o)

        awake_frame_set: set[int] = set()
        awake_boxes_by_f: dict[int, list[list[float]]] = defaultdict(list)
        hold_until = -math.inf
        active_rois: list[tuple[float, list[float]]] = []  # (expire_t, box)

        for fi in sample_frames:
            t = fi / fps
            tot_frames += 1
            active_rois = [(et, b) for et, b in active_rois if et >= t]
            triggered_boxes = []
            for ao in a_by_f.get(fi, []):
                if (
                    float(ao.get("action", 0.0)) >= act_thr
                    or bool(ao.get("low_motion", False))
                    or bool(ao.get("is_confined_stationary", False))
                    or float(ao.get("anomaly") or 0.0) >= 0.80
                ):
                    hold_until = max(hold_until, t + hold_s)
                    triggered_boxes.append(ao["box"])
                    active_rois.append((t + hold_s, ao["box"]))
            if t <= hold_until:
                awake_frames += 1
                awake_frame_set.add(fi)
                if mode == "track":
                    awake_boxes_by_f[fi] = [b for _, b in active_rois]

        kept_b = []
        for bo in sd["evidence"]:
            tot_b_obs += 1
            fi = int(bo["frame"])
            if mode == "frame":
                if fi in awake_frame_set:
                    kept_b.append(bo)
                    awake_b_obs += 1
            else:
                if fi in awake_frame_set:
                    bc = centroid(bo["box"])
                    if any(iou(bo["box"], tb) >= 0.10 or math.dist(bc, centroid(tb)) <= 0.12 for tb in awake_boxes_by_f[fi]):
                        kept_b.append(bo)
                        awake_b_obs += 1
        filtered_s[stem] = {**sd, "evidence": kept_b}

    stats = {
        "mode": mode,
        "act_thr": act_thr,
        "hold_s": hold_s,
        "total_sampled_frames": tot_frames,
        "awake_frames": awake_frames,
        "frame_wake_ratio": round(awake_frames / max(tot_frames, 1), 4),
        "frame_compute_saved_pct": round(100.0 * (1.0 - awake_frames / max(tot_frames, 1)), 2),
        "total_b_track_obs": tot_b_obs,
        "awake_b_track_obs": awake_b_obs,
        "b_track_wake_ratio": round(awake_b_obs / max(tot_b_obs, 1), 4),
        "b_track_compute_saved_pct": round(100.0 * (1.0 - awake_b_obs / max(tot_b_obs, 1)), 2),
    }
    return filtered_s, stats


def _oof_fusion_sensitivity() -> list[dict]:
    """Recompute exact Balanced-1208 OOF probabilities from exported fold_0..4 checkpoints."""
    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r8_balanced_splits.json").read_text(encoding="utf-8"))
    oof_rep = json.loads((V10_DIR / "oof_report.json").read_text(encoding="utf-8"))
    platt_tcn = oof_rep["calibrations_continuous_oof"]["V10_TCN_platt"]
    platt_sem = oof_rep["calibrations_continuous_oof"]["V10_Semantic_platt"]

    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    xs_all = sem_data["X"].float()
    y_np = tcn_data["y"].long().numpy()
    groups = [str(g) for g in tcn_data["groups"]]
    fog = splits["fold_of_group"]
    sel = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    folds = np.array([int(fog[g]) for g in groups], dtype=np.int64)

    d_tcn = np.zeros(len(y_np), dtype=np.float32)
    d_sem = np.zeros(len(y_np), dtype=np.float32)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM
    from scripts.v8_multi_water_retrain import fit_semantic_l2norm_weighted

    for k in range(5):
        va = np.where(folds == k)[0]
        fd = OOF_DIR / f"fold_{k}"
        t_mod, _ = load_tcn_checkpoint(fd / "motion_tcn_surface.pth", device=str(device))
        t_mod.eval()
        s_ckpt = torch.load(fd / "semantic.pth", map_location="cpu", weights_only=False)
        from drone_rescue.temporal.video_clip import VideoClipClassifier
        s_mod = VideoClipClassifier(VIDEO_CLIP_DIM)
        s_mod.load_state_dict(s_ckpt["state_dict"])
        s_mod.eval()
        with torch.no_grad():
            wl, _ = t_mod(x_all[va].to(device), m_all[va].to(device))
            d_tcn[va] = (wl[:, 1] - wl[:, 0]).cpu().numpy()
            sl, _ = s_mod(xs_all[va].unsqueeze(1))
            d_sem[va] = (sl[:, 1] - sl[:, 0]).numpy()
        del t_mod, s_mod

    pt = np.vectorize(_sigmoid)(platt_tcn[0] * d_tcn + platt_tcn[1])
    ps = np.vectorize(_sigmoid)(platt_sem[0] * d_sem + platt_sem[1])

    xn = x_all.numpy()
    wb = np.maximum(0.0, xn[..., 10]).mean(axis=1)
    ex = np.maximum(0.0, xn[..., 15]).mean(axis=1)
    nr = np.clip((wb - 0.10) / 0.25, 0.0, 1.0)
    dom = wb / (wb + ex + 1e-4)

    out = []
    for w in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80):
        pj = np.array([fuse(float(a), float(b), w) for a, b in zip(pt[sel], ps[sel])])
        m = binary_metrics(y_np[sel], pj)
        out.append({"scheme": f"fixed_{w:.2f}", "w_min": w, "w_max": w, "auroc": m["roc_auc"], "bal_acc": m["thr_50"]["balanced_accuracy"], "fpr": m["thr_50"]["fpr"], "f1": m["thr_50"]["f1"]})
    for w_hi, span in ((0.72, 0.12), (0.75, 0.20), (0.75, 0.10)):
        ws = w_hi - span * nr[sel] * dom[sel]
        pj = np.array([fuse(float(a), float(b), float(wi)) for a, b, wi in zip(pt[sel], ps[sel], ws)])
        m = binary_metrics(y_np[sel], pj)
        out.append({"scheme": f"adaptive_[{w_hi-span:.2f},{w_hi:.2f}]", "w_min": round(w_hi - span, 2), "w_max": w_hi, "mean_w": round(float(ws.mean()), 4), "auroc": m["roc_auc"], "bal_acc": m["thr_50"]["balanced_accuracy"], "fpr": m["thr_50"]["fpr"], "f1": m["thr_50"]["f1"]})
    return out


def _profile_model(name: str, fn_build, inp_args, *, device: str = "cuda:0", runs: int = 20, params_m_override=None, gflops_override=None) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mod = fn_build()
    if params_m_override is None or gflops_override is None:
        try:
            macs, params = thop_profile(mod, inputs=inp_args, verbose=False)
            params_m = round(float(params) / 1e6, 3)
            gflops = round(2.0 * float(macs) / 1e9, 3)
        except Exception as e:
            params_m = round(sum(p.numel() for p in mod.parameters()) / 1e6, 3) if hasattr(mod, "parameters") else None
            gflops = None
            print(f"  [thop warn] {name}: {e}", flush=True)
    else:
        params_m, gflops = params_m_override, gflops_override

    # Warmup & CUDA event timing
    with torch.inference_mode():
        for _ in range(5):
            _ = mod(*inp_args)
        torch.cuda.synchronize()
        ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
        ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
        for i in range(runs):
            ev_s[i].record()
            _ = mod(*inp_args)
            ev_e[i].record()
        torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(ev_s, ev_e)]
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    res = {
        "module": name,
        "params_M": params_m,
        "gflops": gflops,
        "mean_ms": round(float(statistics.mean(times)), 2),
        "std_ms": round(float(statistics.stdev(times)), 2) if len(times) > 1 else 0.0,
        "peak_vram_mb": peak_mb,
    }
    del mod
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [profile] {name:34s} | params={res['params_M']}M | GFLOPs={res['gflops']} | {res['mean_ms']:.2f}±{res['std_ms']:.2f}ms | VRAM={res['peak_vram_mb']}MB", flush=True)
    return res


def _profile_all_models(wake_ratio_track: float, avg_tracks_per_frame: float) -> dict:
    device = "cuda:0"
    rows = []

    def _yolo_thop(path: Path, sz: int, batch: int = 1):
        y = YOLO(str(path))
        net = y.model.to(device).eval().float()
        x = torch.randn(batch, 3, sz, sz, device=device)
        return net, (x,)

    # YOLO26m single & 2x2 tiled (5 views)
    for label, sz, b in [
        ("YOLO26m_WiSEFT_640_single", 640, 1),
        ("YOLO26m_WiSEFT_640_tiled5", 640, 5),
    ]:
        net, inp = _yolo_thop(WISEFT_DET, sz, b)
        rows.append(_profile_model(label, lambda n=net: n, inp, device=device))

    for label, sz in [("YOLO11s_ReviewFT_960", 960), ("YOLO11s_ReviewFT_384_roi", 384)]:
        net, inp = _yolo_thop(REVIEW_DET, sz, 1)
        rows.append(_profile_model(label, lambda n=net: n, inp, device=device))

    # Motion TCN 3-seed ensemble
    tcn_ens, _ = load_tcn_checkpoint(SURF_P, device=device)
    tcn_ens.eval()
    tcn_in = (torch.randn(1, 16, 32, device=device), torch.ones(1, 16, dtype=torch.bool, device=device))
    p_m = round(sum(p.numel() for p in tcn_ens.parameters()) / 1e6, 4)
    # thop on one member x3
    m0 = tcn_ens.members[0]
    mac0, _ = thop_profile(m0, inputs=tcn_in, verbose=False)
    rows.append(_profile_model("MotionTCN_3seed_Ensemble", lambda: tcn_ens, tcn_in, device=device, params_m_override=p_m, gflops_override=round(2.0 * 3.0 * float(mac0) / 1e9, 5)))

    # Normality model
    n_mod, _ = load_normality_checkpoint(NORM_P, device=device)
    n_mod.eval()
    rows.append(_profile_model("NormalSwimAnomalyModel", lambda: n_mod, tcn_in, device=device))

    # YOLOv8m (B-branch)
    net_b, inp_b = _yolo_thop(SEM_DET, 640, 1)
    rows.append(_profile_model("YOLOv8m_SemanticDet_640", lambda: net_b, inp_b, device=device))
    net_b5, inp_b5 = _yolo_thop(SEM_DET, 640, 5)
    rows.append(_profile_model("YOLOv8m_SemanticDet_640_tiled5", lambda: net_b5, inp_b5, device=device))

    # Swin3DMultiScaleEncoder (B-branch 16-frame clip, per track)
    enc = Swin3DMultiScaleEncoder().to(device).eval()
    sw22 = torch.randn(1, 3, 16, 160, 160, device=device)
    sw16 = torch.randn(1, 3, 16, 112, 112, device=device)
    r222 = torch.randn(1, 3, 16, 112, 112, device=device)
    enc_params_m = round(sum(p.numel() for p in enc.parameters()) / 1e6, 3)
    try:
        m1, _ = thop_profile(enc.backbone, inputs=(sw22,), verbose=False)
        m2, _ = thop_profile(enc.backbone, inputs=(sw16,), verbose=False)
        m3, _ = thop_profile(enc.r2_backbone, inputs=(r222,), verbose=False)
        enc_gflops = round(2.0 * float(m1 + m2 + m3) / 1e9, 3)
    except Exception:
        enc_gflops = None

    def _enc_fwd(w, t, r):
        with torch.amp.autocast("cuda"):
            enc._sw_buf.clear()
            enc.backbone(w)
            ew = enc._sw_buf.pop()
            enc._sw_buf.clear()
            enc.backbone(t)
            et = enc._sw_buf.pop()
            enc._r2_buf.clear()
            enc.r2_backbone(r)
            er = enc._r2_buf.pop()
        return torch.cat([ew.float(), et.float(), er.float()], dim=-1)

    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            _ = _enc_fwd(sw22, sw16, r222)
        torch.cuda.synchronize()
        es = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        ee = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        for i in range(10):
            es[i].record()
            _ = _enc_fwd(sw22, sw16, r222)
            ee[i].record()
        torch.cuda.synchronize()
        ts = [s.elapsed_time(e) for s, e in zip(es, ee)]
        vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    enc_row = {
        "module": "Swin3D_T_dual_plus_R2P1D18_16f",
        "params_M": enc_params_m,
        "gflops": enc_gflops,
        "mean_ms": round(float(statistics.mean(ts)), 2),
        "std_ms": round(float(statistics.stdev(ts)), 2),
        "peak_vram_mb": vram,
    }
    rows.append(enc_row)
    print(f"  [profile] {enc_row['module']:34s} | params={enc_row['params_M']}M | GFLOPs={enc_row['gflops']} | {enc_row['mean_ms']:.2f}±{enc_row['std_ms']:.2f}ms | VRAM={enc_row['peak_vram_mb']}MB", flush=True)
    del enc, sw22, sw16, r222
    gc.collect()
    torch.cuda.empty_cache()

    by_name = {r["module"]: r for r in rows}
    a_step_ms = (
        by_name["YOLO26m_WiSEFT_640_tiled5"]["mean_ms"]
        + by_name["YOLO11s_ReviewFT_960"]["mean_ms"]
        + avg_tracks_per_frame * (by_name["MotionTCN_3seed_Ensemble"]["mean_ms"] + by_name["NormalSwimAnomalyModel"]["mean_ms"])
    )
    b_step_ms_full = by_name["YOLOv8m_SemanticDet_640_tiled5"]["mean_ms"] + avg_tracks_per_frame * by_name["Swin3D_T_dual_plus_R2P1D18_16f"]["mean_ms"]
    always_on_ms = a_step_ms + b_step_ms_full
    ev_trig_ms = a_step_ms + wake_ratio_track * b_step_ms_full
    return {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "modules": rows,
        "avg_tracks_per_sampled_frame": round(avg_tracks_per_frame, 3),
        "a_branch_ms_per_10hz_step": round(a_step_ms, 2),
        "b_branch_always_on_ms_per_10hz_step": round(b_step_ms_full, 2),
        "always_on_dual_ms_per_10hz_step": round(always_on_ms, 2),
        "always_on_dual_effective_hz": round(1000.0 / max(always_on_ms, 1e-6), 2),
        "always_on_dual_realtime_ratio": round(100.0 / max(always_on_ms, 1e-6), 3),
        "event_triggered_ms_per_10hz_step": round(ev_trig_ms, 2),
        "event_triggered_effective_hz": round(1000.0 / max(ev_trig_ms, 1e-6), 2),
        "event_triggered_realtime_ratio": round(100.0 / max(ev_trig_ms, 1e-6), 3),
        "speedup_factor": round(always_on_ms / max(ev_trig_ms, 1e-6), 2),
        "b_wake_ratio_used": wake_ratio_track,
    }


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_video_specs()
    m_raw = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_motion.json").read_text(encoding="utf-8")) for s in specs}
    s_raw = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_semantic.json").read_text(encoding="utf-8")) for s in specs}
    m_conf = {k: enrich_evidence_with_confinement([v])[0] for k, v in m_raw.items()}
    s_conf = _enrich_semantic_with_confinement(s_raw)

    # Average tracks per sampled frame on 13 videos
    tot_f_all = sum(len({int(o["frame"]) for o in m_raw[s["stem"]]["evidence"]}) for s in specs)
    tot_obs_all = sum(len(m_raw[s["stem"]]["evidence"]) for s in specs)
    avg_tr_per_f = tot_obs_all / max(tot_f_all, 1)

    pol_def = DualPolicy()
    cv_q95 = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0, normal_damping=0.55, passive_guard=True, semantic_person_fallback=False)
    sp_def = SubmersionPolicy()

    # 1. E7 reference
    e7_res = {
        s["stem"]: decide(
            associate(m_conf[s["stem"]]["evidence"], s_raw[s["stem"]]["evidence"]),
            float(s["fps"]), int(s["frame_count"]), pol_def,
            vessel_context=True, cross_verify=cv_q95, confinement_aware=True,
            submersion=sp_def, water_adaptive=True, decouple_fast_review=True, passive_dual_confirm=True,
        )
        for s in specs
    }
    e7_score = _score_r6_r8_decisions(specs, e7_res)

    # 1A. E5 operating-point sweep & E5+confinement
    e5_sweep = []
    for v_req in (8, 10):
        for s_thr in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97):
            p = DualPolicy(yellow=0.60, solo=s_thr, fast=s_thr, weight=0.70, votes=v_req)
            rs = {s["stem"]: decide(associate([], s_raw[s["stem"]]["evidence"]), float(s["fps"]), int(s["frame_count"]), p, semantic_internal=True, vessel_context=True) for s in specs}
            e5_sweep.append({"mode": "E5_semantic_only", "solo": s_thr, "votes": v_req, **_score_r6_r8_decisions(specs, rs)})
    e5_conf_sweep = []
    for v_req in (8, 10):
        for s_thr in (0.85, 0.90, 0.93, 0.95, 0.97):
            p = DualPolicy(yellow=0.60, solo=s_thr, fast=s_thr, weight=0.70, votes=v_req)
            rs = {s["stem"]: decide(associate([], s_conf[s["stem"]]["evidence"]), float(s["fps"]), int(s["frame_count"]), p, semantic_internal=True, vessel_context=True, confinement_aware=True) for s in specs}
            e5_conf_sweep.append({"mode": "E5_semantic_plus_confinement", "solo": s_thr, "votes": v_req, **_score_r6_r8_decisions(specs, rs)})

    print("=== E5 vs E5+Confinement vs E7 (Pure-Neg Red FA <= 0.50/m) ===")
    print(f"  E7_full_v10_plus             | R={e7_score['overall_red_hits']}/11 T1={e7_score['tier1_red_hits']}/6 | TotFA={e7_score['overall_red_fa']} ({e7_score['overall_red_fa_per_min']:.2f}/m) | NegY={e7_score['pure_neg_yellow_fa_per_min']:.2f}/m NegR={e7_score['pure_neg_red_fa']} ({e7_score['pure_neg_red_fa_per_min']:.2f}/m)")
    for row in e5_sweep + e5_conf_sweep:
        print(f"  {row['mode']:28s} s={row['solo']:.2f} v={row['votes']:2d} | R={row['overall_red_hits']}/11 T1={row['tier1_red_hits']}/6 | TotFA={row['overall_red_fa']:2d} ({row['overall_red_fa_per_min']:5.2f}/m) | NegY={row['pure_neg_yellow_fa_per_min']:4.2f}/m NegR={row['pure_neg_red_fa']} ({row['pure_neg_red_fa_per_min']:.2f}/m)")

    # 2. Event-Triggered B-branch analysis
    ev_trig_results = []
    for mode, thr, hs in [("frame", 0.40, 1.5), ("track", 0.40, 1.5), ("track", 0.50, 1.5)]:
        s_filt, st = _simulate_event_triggered(specs, m_conf, s_raw, act_thr=thr, hold_s=hs, mode=mode)
        rs = {
            s["stem"]: decide(
                associate(m_conf[s["stem"]]["evidence"], s_filt[s["stem"]]["evidence"]),
                float(s["fps"]), int(s["frame_count"]), pol_def,
                vessel_context=True, cross_verify=cv_q95, confinement_aware=True,
                submersion=sp_def, water_adaptive=True, decouple_fast_review=True, passive_dual_confirm=True,
            )
            for s in specs
        }
        ev_trig_results.append({"stats": st, "metrics": _score_r6_r8_decisions(specs, rs)})
    print("\n=== EVENT-TRIGGERED B-BRANCH ===")
    for r in ev_trig_results:
        st, mt = r["stats"], r["metrics"]
        print(f"  mode={st['mode']:5s} thr={st['act_thr']:.2f} | frame_saved={st['frame_compute_saved_pct']:5.2f}% b_trk_saved={st['b_track_compute_saved_pct']:5.2f}% | R={mt['overall_red_hits']}/11 T1={mt['tier1_red_hits']}/6 NegR={mt['pure_neg_red_fa']} ({mt['pure_neg_red_fa_per_min']:.2f}/m)")

    # 3A. OOF fusion weight sensitivity
    print("\n=== OOF FUSION SENSITIVITY (Balanced-1208) ===")
    oof_fuse_sens = _oof_fusion_sensitivity()
    for row in oof_fuse_sens:
        print(f"  {row['scheme']:24s} | AUC={row['auroc']:.4f} | BalAcc={row['bal_acc']*100:5.2f}% | FPR={row['fpr']*100:5.2f}%")

    # 3B. strong_prog & newborn age sensitivity (verify exact parity at default 1.8 / 0.80 / 1.0)
    mir_def = {
        s["stem"]: _decide_with_prog_params(
            associate(m_conf[s["stem"]]["evidence"], s_raw[s["stem"]]["evidence"]),
            float(s["fps"]), int(s["frame_count"]), pol_def, cv=cv_q95, disp_thr=1.8, str_thr=0.80, min_age_s=1.0, subm_pol=sp_def,
        )
        for s in specs
    }
    mir_sc = _score_r6_r8_decisions(specs, mir_def)
    assert mir_sc["overall_red_hits"] == e7_score["overall_red_hits"] and mir_sc["pure_neg_red_fa"] == e7_score["pure_neg_red_fa"], f"Mirror parity mismatch: {mir_sc} vs {e7_score}"
    prog_sens = []
    for db in (1.5, 1.8, 2.2, 2.5, 999.0):
        rs = {s["stem"]: _decide_with_prog_params(associate(m_conf[s["stem"]]["evidence"], s_raw[s["stem"]]["evidence"]), float(s["fps"]), int(s["frame_count"]), pol_def, cv=cv_q95, disp_thr=db, str_thr=0.80, min_age_s=1.0, subm_pol=sp_def) for s in specs}
        prog_sens.append({"disp_b_thr": db, **_score_r6_r8_decisions(specs, rs)})
    age_sens = []
    for ag in (0.0, 0.6, 1.0, 1.5, 2.0):
        rs = {s["stem"]: _decide_with_prog_params(associate(m_conf[s["stem"]]["evidence"], s_raw[s["stem"]]["evidence"]), float(s["fps"]), int(s["frame_count"]), pol_def, cv=cv_q95, disp_thr=1.8, str_thr=0.80, min_age_s=ag, subm_pol=sp_def) for s in specs}
        age_sens.append({"min_age_s": ag, **_score_r6_r8_decisions(specs, rs)})

    # 3C. SubmersionWatchdog timer sweep
    subm_sens = []
    for tag, dy, dr, cy, cr in [("fast_5_10", 5.0, 10.0, 12.0, 20.0), ("default_7_14", 7.0, 14.0, 16.0, 26.0), ("wide_10_20", 10.0, 20.0, 20.0, 32.0)]:
        sp_t = SubmersionPolicy(distress_yellow_s=dy, distress_red_s=dr, calm_yellow_s=cy, calm_red_s=cr)
        rs = {s["stem"]: decide(associate(m_conf[s["stem"]]["evidence"], s_raw[s["stem"]]["evidence"]), float(s["fps"]), int(s["frame_count"]), pol_def, vessel_context=True, cross_verify=cv_q95, confinement_aware=True, submersion=sp_t, water_adaptive=True, decouple_fast_review=True, passive_dual_confirm=True) for s in specs}
        sc = _score_r6_r8_decisions(specs, rs)
        agg = Counter()
        for v in rs.values():
            for sk, sv in v.get("submersion_stats", {}).items():
                agg[sk] += int(sv)
        subm_sens.append({"tag": tag, "timers": [dy, dr, cy, cr], "subm_stats": dict(agg), "pure_neg_subm_y": sc["pure_neg_subm_y"], "pure_neg_subm_r": sc["pure_neg_subm_r"]})

    # 4. Complexity & CUDA latency profiling
    print("\n=== THOP & CUDA COMPLEXITY PROFILING ===")
    best_ev = next(r for r in ev_trig_results if r["stats"]["mode"] == "track" and r["stats"]["act_thr"] == 0.40)
    complexity = _profile_all_models(best_ev["stats"]["b_track_wake_ratio"], avg_tr_per_f)

    report = {
        "schema_version": "tim_phase1_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "e7_reference": e7_score,
        "e5_operating_curve": e5_sweep,
        "e5_plus_confinement_curve": e5_conf_sweep,
        "event_triggered_b_branch": ev_trig_results,
        "sensitivity": {
            "oof_fusion_weights": oof_fuse_sens,
            "strong_prog_disp_b": prog_sens,
            "newborn_agreement_age_s": age_sens,
            "submersion_timers": subm_sens,
        },
        "complexity_profiling": complexity,
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    out_p = OUT_DIR / "phase1_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved {out_p} in {report['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
