"""Zero-tuning end-to-end 23-segment historical regression using best_wiseft.pt
(YOLO26m WiSE-FT 50/50 soup from R6+R7) + V9 TCN/Semantic/Normality + raw (a=1.0)
+ Idea #1 (confinement) + Idea #2 (SubmersionWatchdog) + wave-SNR water-adaptive fusion.

Reuses existing outputs/experiments/dual_v9/motion_v9.cache.json (base_o2m baseline) and
semantic_v9.cache.json (independent B-branch), and writes strictly to:
  - outputs/experiments/dual_v9/motion_v9_wiseft.cache.json
  - outputs/experiments/dual_v9/wiseft_regression_report.json

Does NOT modify configs/dual_v2.json, best_o2m.pt, or prior caches/reports.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, _adaptive_weight, associate, decide
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.v4_oof_calibration_and_ablation import check_parity, compact_branch, recalibrate_evidence
from scripts.v4_train_and_eval_cross_verify import (
    POSE_ONNX,
    REVIEW_DET,
    VESSEL_DET,
    extract_branch_cached,
)

V9_DIR = ROOT / "outputs/experiments/dual_v9"
WISEFT_DET = V9_DIR / "yolo_upgrade/best_wiseft.pt"
SURF_P = V9_DIR / "motion_tcn_v9_surface.pth"
AER_P = V9_DIR / "motion_tcn_v9_aerial.pth"
NORM_P = V9_DIR / "normality_v9.pth"
BASE_MOTION_CACHE = V9_DIR / "motion_v9.cache.json"
WISEFT_MOTION_CACHE = V9_DIR / "motion_v9_wiseft.cache.json"
SEM_CACHE = V9_DIR / "semantic_v9.cache.json"


def _obs_stats(rows: list[dict], policy_w: float = 0.70) -> dict:
    total = 0
    verified = 0
    wave_bgs: list[float] = []
    excess_flows: list[float] = []
    w_fuses: list[float] = []
    for r in rows:
        for o in r.get("evidence", []):
            total += 1
            if o.get("verified") and o.get("reason") == "supported":
                verified += 1
            if o.get("wave_bg") is not None:
                wave_bgs.append(float(o["wave_bg"]))
            if o.get("excess_flow") is not None:
                excess_flows.append(float(o["excess_flow"]))
            if o.get("wave_bg") is not None and o.get("excess_flow") is not None:
                w_fuses.append(_adaptive_weight(o, policy_w))
    out: dict = {"total_obs": total, "verified_supported_obs": verified}
    if wave_bgs:
        out["wave_bg_summary"] = {
            "min": round(float(np.min(wave_bgs)), 4),
            "median": round(float(np.median(wave_bgs)), 4),
            "p95": round(float(np.percentile(wave_bgs, 95)), 4),
            "max": round(float(np.max(wave_bgs)), 4),
        }
    if excess_flows:
        out["excess_flow_summary"] = {
            "min": round(float(np.min(excess_flows)), 4),
            "median": round(float(np.median(excess_flows)), 4),
            "p95": round(float(np.percentile(excess_flows, 95)), 4),
            "max": round(float(np.max(excess_flows)), 4),
        }
    if w_fuses:
        out["w_fuse_summary"] = {
            "min": round(float(np.min(w_fuses)), 4),
            "mean": round(float(np.mean(w_fuses)), 4),
            "max": round(float(np.max(w_fuses)), 4),
        }
    return out


def main() -> None:
    t0 = time.monotonic()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if not WISEFT_DET.is_file():
        raise FileNotFoundError(f"Missing WiSE-FT weights: {WISEFT_DET}")
    if not BASE_MOTION_CACHE.is_file() or not SEM_CACHE.is_file():
        raise FileNotFoundError("Missing baseline motion_v9.cache.json or semantic_v9.cache.json")

    manifest_rows = read_manifest(ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json", graded=True)
    items = [
        dict(video=str(r["video"]), video_sha256=r["video_sha256"], start_frame=r.get("start_frame", 0), end_frame=r.get("end_frame"))
        for r in manifest_rows
    ]
    labels = [
        dict(video_sha256=r["video_sha256"], start_frame=r.get("start_frame", 0), end_frame=r.get("end_frame"),
             events=r["events"], event_targets=r.get("event_targets", []), group=r["group"])
        for r in manifest_rows
    ]

    mw_cache = extract_branch_cached(
        WISEFT_MOTION_CACHE,
        "motion_v9_wiseft",
        items,
        dict(
            detector_weights=WISEFT_DET,
            temporal_weights=SURF_P,
            aerial_weights=AER_P,
            normality_weights=NORM_P,
            review_weights=REVIEW_DET,
            pose_weights=POSE_ONNX,
            vessel_weights=VESSEL_DET,
            confidence=0.18,
            tracking_confidence=0.06,
            cooperative=True,
            imgsz=640,
            tiled=True,
            tile_grid=2,
            review_scale=3,
            temporal_weight=0.85,
        ),
        device=device,
    )

    m_base = json.loads(BASE_MOTION_CACHE.read_text(encoding="utf-8"))["rows"]
    mw_orig = mw_cache["rows"]
    s_orig = json.loads(SEM_CACHE.read_text(encoding="utf-8"))["rows"]

    diff_mw = check_parity(mw_orig, recalibrate_evidence(mw_orig, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True))
    if diff_mw >= 5e-4:
        raise RuntimeError(f"Parity failed on motion_v9_wiseft: {diff_mw}")
    print(f"Parity check passed: motion_v9_wiseft max_abs_diff={diff_mw:.3e}", flush=True)

    mw_conf = enrich_evidence_with_confinement(mw_orig)

    policy = DualPolicy()
    subm_pol = SubmersionPolicy()
    cv_q95 = CrossVerifyPolicy(
        anomaly_confirm=0.45,
        anomaly_veto=0.25,
        anomaly_unknown_yellow=1.0,
        normal_damping=0.55,
        passive_guard=True,
        semantic_person_fallback=True,
    )

    arms = [
        ("B0_base_o2m_raw_70_30", m_base, s_orig, None, False, None, False),
        ("W1_wiseft_raw_70_30", mw_orig, s_orig, None, False, None, False),
        ("W2_wiseft_raw_adaptive", mw_orig, s_orig, None, False, None, True),
        ("W3_wiseft_raw_adaptive_idea1_idea2", mw_conf, s_orig, None, True, subm_pol, True),
        ("W4_wiseft_raw_cv_fb_adaptive_idea1_idea2", mw_conf, s_orig, cv_q95, True, subm_pol, True),
    ]

    results = {}
    for name, ms, ss, cv, conf_on, sp, w_adapt in arms:
        eval_rows = []
        quad_cnt = Counter()
        subm_agg = Counter()
        for a, b in zip(ms, ss, strict=True):
            meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
            meta["motion_result"] = decide(
                associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy,
                vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
                submersion=sp, water_adaptive=w_adapt,
            )
            meta["semantic_result"] = decide(
                associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy,
                semantic_internal=True, vessel_context=True,
            )
            g_res = decide(
                associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy,
                vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
                submersion=sp, water_adaptive=w_adapt,
            )
            if cv is not None:
                for o in g_res["observations"]:
                    quad_cnt[o.get("cv_quadrant", "none")] += 1
            if sp is not None and "submersion_stats" in g_res:
                for sk, sv in g_res["submersion_stats"].items():
                    subm_agg[sk] += int(sv)
            meta["graded"] = g_res
            eval_rows.append(meta)
        sc = score_dual_predictions({"rows": eval_rows}, labels)
        results[name] = {
            "motion": compact_branch(sc["motion_result"]),
            "semantic": compact_branch(sc["semantic_result"]),
            "graded": compact_branch(sc["graded"]),
            "yellow_matched": sorted(sc["graded"]["yellow"]["matched_indices"].keys()),
            "red_matched": sorted(sc["graded"]["red"]["matched_indices"].keys()),
            "cv_quadrant_counts": dict(quad_cnt),
            "submersion_stats": dict(subm_agg) if sp is not None else {},
        }

    base_stats = _obs_stats(m_base)
    wiseft_stats = _obs_stats(mw_orig)

    report = {
        "schema_version": "dual_v9_wiseft_regression_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "thresholds_tuned_on_regression": False,
        "detector_weights": str(WISEFT_DET.relative_to(ROOT).as_posix()),
        "parity_max_abs_diff": diff_mw,
        "motion_obs_stats": {
            "base_o2m": base_stats,
            "best_wiseft": wiseft_stats,
        },
        "arms": results,
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    out_p = V9_DIR / "wiseft_regression_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== MOTION OBSERVATIONS (base_o2m vs best_wiseft) ===")
    print("  base_o2m   :", base_stats)
    print("  best_wiseft:", wiseft_stats)
    print("\n=== 23-SEGMENT REGRESSION (best_wiseft.pt, raw a=1.0, NO tuning) ===")
    for k, r in results.items():
        g = r["graded"]
        sub_s = f" | subm={r['submersion_stats']}" if r["submersion_stats"] else ""
        print(
            f"{k:42s} | Y {g['yellow']['hits']}/9 {r['yellow_matched']} FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | "
            f"R {g['red']['hits']}/9 {r['red_matched']} FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m){sub_s}",
            flush=True,
        )


if __name__ == "__main__":
    main()
