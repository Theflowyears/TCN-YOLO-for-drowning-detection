"""V6 3-Point Controlled Verification Experiment on 23 historical regression segments.

Tests:
  1. S_anomaly pure veto mode (`anomaly_unknown_yellow=1.0`, no standalone yellow Q3)
     on dual_v2's 122 Yellow & 4 Red FAs.
  2. Opt-in `semantic_person_fallback` (independent Branch B YOLOv8m verification rescue
     for persistent `unverified_person` tracks like Event 6 / 7).
  3. 50/50 logit hybrid of dual_v2 + clean SSL-pretrained 3-seed V5b motion TCNs.

Zero threshold tuning on regression; fixed default DualPolicy().
Writes strictly to outputs/experiments/dual_v6/verification_report.json.
Does NOT modify dual_v2/, dual_v4/, dual_v5/, configs/dual_v2.json, or default weights.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.cooperation import SignalGate, make_track_gate, pose_adjusted_risk
from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, decide
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.v4_oof_calibration_and_ablation import _clamp_logit, _sigmoid, compact_branch, recalibrate_evidence

V2_OUT = ROOT / "outputs/experiments/dual_v2"
V4_OUT = ROOT / "outputs/experiments/dual_v4"
V5_OUT = ROOT / "outputs/experiments/dual_v5"
OUT = ROOT / "outputs/experiments/dual_v6"


def attach_anomaly(v2_rows: list[dict], v5_rows: list[dict], *, c85: float, c95: float, scale: float, use_q95: bool) -> list[dict]:
    out = []
    for r2, r5 in zip(v2_rows, v5_rows, strict=True):
        ev = []
        for o2, o5 in zip(r2["evidence"], r5["evidence"], strict=True):
            assert (o2["frame"], str(o2["track"])) == (o5["frame"], str(o5["track"]))
            e = dict(o2)
            anom = o5.get("anomaly")
            if use_q95 and anom is not None:
                raw = c85 + scale * _clamp_logit(anom)
                anom = _sigmoid((raw - c95) / max(scale, 0.5))
            e["anomaly"] = anom
            e["low_motion"] = bool(o5.get("low_motion", False))
            ev.append(e)
        nr = dict(r2)
        nr["evidence"] = ev
        out.append(nr)
    return out


def blend_motion_50_50(v2_rows: list[dict], v5_c1_rows: list[dict]) -> list[dict]:
    """50/50 logit blend of window & latest probs, replayed through exact TemporalPriorityGate."""
    out = []
    for r2, r5 in zip(v2_rows, v5_c1_rows, strict=True):
        gates = {}
        signals = {}
        ev = []
        for o2, o5 in zip(r2["evidence"], r5["evidence"], strict=True):
            assert (o2["frame"], str(o2["track"])) == (o5["frame"], str(o5["track"]))
            p_win = _sigmoid(0.5 * _clamp_logit(o2["window"]) + 0.5 * _clamp_logit(o5["window"]))
            p_lat = _sigmoid(0.5 * _clamp_logit(o2["latest"]) + 0.5 * _clamp_logit(o5["latest"]))
            tid = o2["track"]
            if tid not in gates:
                gates[tid] = make_track_gate(0.18, 0.85)
            dec = gates[tid].update(o2["time"], o2["box"], o2["confidence"], p_win, p_lat, verified=o2["verified"])
            if tid not in signals:
                signals[tid] = SignalGate()
            risk = pose_adjusted_risk(signals[tid], o2["time"], o2["raised"], dec, 0.85)
            e = dict(o2)
            e["window"] = p_win
            e["latest"] = p_lat
            e["action"] = max(0.0, dec.action)
            e["risk"] = risk
            e["reliability"] = dec.reliability
            e["reason"] = dec.reason
            e["anomaly"] = o5.get("anomaly")
            e["low_motion"] = bool(o5.get("low_motion", False))
            ev.append(e)
        nr = dict(r2)
        nr["evidence"] = ev
        out.append(nr)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    v2_m = json.loads((V2_OUT / "motion.jsonl.cache").read_text(encoding="utf-8"))["rows"]
    v2_s = json.loads((V2_OUT / "semantic.jsonl.cache").read_text(encoding="utf-8"))["rows"]
    v5_m = json.loads((V5_OUT / "motion_v5.cache.json").read_text(encoding="utf-8"))["rows"]
    v4_s = json.loads((V4_OUT / "semantic_v4.cache.json").read_text(encoding="utf-8"))["rows"]

    v5_rep = json.loads((V5_OUT / "experiment_report.json").read_text(encoding="utf-8"))
    v4_ab = json.loads((V4_OUT / "ablation_report.json").read_text(encoding="utf-8"))
    am, bm = v5_rep["calibrations_oof_only"]["V5b_platt"]
    as_, bs = v5_rep["calibrations_oof_only"]["semantic_platt"]
    rc = v4_ab["normality_recenter"]
    c85, c95, sc = rc["score_center_q85"], rc["score_center_q95"], rc["score_scale"]

    # Exact alignment check
    aligned_cnt = sum(
        1 for r2, r5 in zip(v2_m, v5_m, strict=True)
        for o2, o5 in zip(r2["evidence"], r5["evidence"], strict=True)
        if (o2["frame"], str(o2["track"])) == (o5["frame"], str(o5["track"]))
    )
    assert aligned_cnt == 4889, f"expected 4889 aligned obs, got {aligned_cnt}"

    # Build streams
    v2_m_q85 = attach_anomaly(v2_m, v5_m, c85=c85, c95=c95, scale=sc, use_q95=False)
    v2_m_q95 = attach_anomaly(v2_m, v5_m, c85=c85, c95=c95, scale=sc, use_q95=True)
    v5b_c1_m = recalibrate_evidence(v5_m, t_old=1.0, a_new=am, b_new=bm, is_motion=True)
    v4_c1_s = recalibrate_evidence(v4_s, t_old=2.50, a_new=as_, b_new=bs, is_motion=False)
    hyb_m = blend_motion_50_50(v2_m, v5b_c1_m)

    manifest_rows = read_manifest(ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json", graded=True)
    labels = [
        dict(
            video_sha256=r["video_sha256"],
            start_frame=r.get("start_frame", 0),
            end_frame=r.get("end_frame"),
            events=r["events"],
            event_targets=r.get("event_targets", []),
            group=r["group"],
        )
        for r in manifest_rows
    ]

    cv_veto = CrossVerifyPolicy(anomaly_confirm=0.55, anomaly_veto=0.35, anomaly_unknown_yellow=1.0,
                                normal_damping=0.55, passive_guard=True, semantic_person_fallback=False)
    cv_veto_fb = CrossVerifyPolicy(anomaly_confirm=0.55, anomaly_veto=0.35, anomaly_unknown_yellow=1.0,
                                   normal_damping=0.55, passive_guard=True, semantic_person_fallback=True)
    cv_q95_veto_fb = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                                       normal_damping=0.55, passive_guard=True, semantic_person_fallback=True)

    arms = [
        ("M0_dual_v2_baseline", "diagnostic_v2", v2_m_q85, v2_s, None),
        ("M1_v2_veto_only", "hybrid_v2_plus_normality", v2_m_q85, v2_s, cv_veto),
        ("M2_v2_veto_fallback", "hybrid_v2_plus_normality", v2_m_q85, v2_s, cv_veto_fb),
        ("M3_v2_q95_veto_fallback", "hybrid_v2_plus_normality", v2_m_q95, v2_s, cv_q95_veto_fb),
        ("M4_v5b_clean_veto_fallback", "pure_clean", v5b_c1_m, v4_c1_s, cv_veto_fb),
        ("M5_hybrid_semV2_no_cv", "hybrid_v2_v5b", hyb_m, v2_s, None),
        ("M6_hybrid_semV2_veto_fallback", "hybrid_v2_v5b", hyb_m, v2_s, cv_veto_fb),
        ("M7_hybrid_semV4_veto_fallback", "hybrid_v2_v5b", hyb_m, v4_c1_s, cv_veto_fb),
    ]

    policy = DualPolicy()
    results = {}
    print("=== V6 3-POINT VERIFICATION MATRIX (23 segments / 9 events, fixed DualPolicy) ===")
    for name, provenance, ms, ss, cv in arms:
        eval_rows = []
        quad_cnt = Counter()
        fb_cnt = 0
        for a, b in zip(ms, ss, strict=True):
            meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
            m_res = decide(associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
            s_res = decide(associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy, semantic_internal=True, vessel_context=True)
            g_res = decide(associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
            if cv is not None:
                for o in g_res["observations"]:
                    quad_cnt[o.get("cv_quadrant", "none")] += 1
                    if o.get("fallback_verified"):
                        fb_cnt += 1
            meta["motion_result"] = m_res
            meta["semantic_result"] = s_res
            meta["graded"] = g_res
            eval_rows.append(meta)
        sc_res = score_dual_predictions({"rows": eval_rows}, labels)
        g = compact_branch(sc_res["graded"])
        results[name] = {
            "provenance": provenance,
            "motion": compact_branch(sc_res["motion_result"]),
            "semantic": compact_branch(sc_res["semantic_result"]),
            "graded": g,
            "yellow_matched": list(sc_res["graded"]["yellow"]["matched_indices"].keys()),
            "red_matched": list(sc_res["graded"]["red"]["matched_indices"].keys()),
            "cv_quadrant_counts": dict(quad_cnt),
            "fallback_verified_obs": fb_cnt,
        }
        sup = quad_cnt.get("normal_swim_suppressed", 0)
        print(
            f"{name:32s} [{provenance:24s}] | "
            f"Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | "
            f"R {g['red']['hits']}/9 FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m) | "
            f"sup={sup:3d} fb={fb_cnt:3d}"
        )

    assert results["M0_dual_v2_baseline"]["graded"]["yellow"]["hits"] == 7
    assert results["M0_dual_v2_baseline"]["graded"]["yellow"]["false_alerts"] == 122
    assert results["M0_dual_v2_baseline"]["graded"]["red"]["false_alerts"] == 4

    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "thresholds_tuned_on_regression": False,
        "aligned_observations": aligned_cnt,
        "note": "dual_v2 weights remain diagnostic_only due to historical unreviewed auto-candidates; only M4 is pure Tier-A/B clean.",
        "results": results,
    }
    (OUT / "verification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
