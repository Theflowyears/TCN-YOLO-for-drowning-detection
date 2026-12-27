"""Zero-tuning end-to-end 23-segment historical regression comparing:
  - old yolo11s.pt reviewer vs fine-tuned best_review.pt reviewer
  - base_o2m.pt detector vs best_wiseft.pt detector
  - V10 TCN/Semantic/Normality (R1-R8) + fixed fallback=0.95 + water_adaptive + Idea #1 + Idea #2
  - Clearly labeled `diagnostic_only` Red-threshold sensitivity table (NO tuning selected!)
  - Per-event (all 9 events) Red-miss autopsy before vs after best_review.pt

Writes strictly to outputs/experiments/dual_v10/red_fix_report.json.
Does NOT modify configs/dual_v2.json, best_o2m.pt, yolo11s.pt, or prior dual_v2..v9 outputs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, decide
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from drone_rescue.tracking.geometry import iou
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.v4_oof_calibration_and_ablation import check_parity, compact_branch, recalibrate_evidence
from scripts.v4_train_and_eval_cross_verify import (
    MOTION_DET,
    POSE_ONNX,
    REVIEW_DET,
    SEM_DET,
    VESSEL_DET,
    extract_branch_cached,
)

V9_DIR = ROOT / "outputs/experiments/dual_v9"
V10_DIR = ROOT / "outputs/experiments/dual_v10"
WISEFT_DET = V9_DIR / "yolo_upgrade/best_wiseft.pt"
NEW_REVIEW_DET = V10_DIR / "yolo11s_review_ft/best_review.pt"
SURF_P = V10_DIR / "motion_tcn_v10_surface.pth"
AER_P = V10_DIR / "motion_tcn_v10_aerial.pth"
SEM_P = V10_DIR / "semantic_v10.pth"
NORM_P = V10_DIR / "normality_v10.pth"


def _obs_counts(rows: list[dict]) -> dict:
    total = ver_sup = unv_sup = 0
    for r in rows:
        for o in r.get("evidence", []):
            total += 1
            if o.get("verified") and o.get("reason") == "supported":
                ver_sup += 1
            elif not o.get("verified") and o.get("reason") == "unverified_person":
                unv_sup += 1
    return {
        "total_obs": total,
        "verified_supported_obs": ver_sup,
        "unverified_person_blocked_obs": unv_sup,
    }


def _eval_arm(ms, ss, labels, policy, *, cv=None, conf_on=False, sp=None, w_adapt=False) -> dict:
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
    return {
        "motion": compact_branch(sc["motion_result"]),
        "semantic": compact_branch(sc["semantic_result"]),
        "graded": compact_branch(sc["graded"]),
        "yellow_matched": sorted(sc["graded"]["yellow"]["matched_indices"].keys()),
        "red_matched": sorted(sc["graded"]["red"]["matched_indices"].keys()),
        "cv_quadrant_counts": dict(quad_cnt),
        "submersion_stats": dict(subm_agg) if sp is not None else {},
    }


def _autopsy_events(manifest, m_rows, s_rows, policy) -> list[dict]:
    out = []
    ev_idx = 0
    for seg_i, (man, ma, sb) in enumerate(zip(manifest, m_rows, s_rows)):
        evs = man.get("events") or []
        tgs = man.get("event_targets") or []
        if not evs:
            continue
        fps = ma["fps"]
        cnt = ma["frame_count"]
        g_res = decide(associate(ma["evidence"], sb["evidence"]), fps, cnt, policy, vessel_context=True, explain=True)
        for k, ev in enumerate(evs):
            s_f, e_f = int(ev[0]), int(ev[1])
            tg = tgs[k] if k < len(tgs) else None
            t_boxes = {}
            if isinstance(tg, dict):
                for fi_s, b in (tg.get("boxes") or tg).items():
                    if str(fi_s).isdigit() and isinstance(b, (list, tuple)) and len(b) == 4:
                        t_boxes[int(fi_s)] = b
            elif isinstance(tg, list):
                for item in tg:
                    if isinstance(item, dict) and "frame" in item and "box" in item:
                        t_boxes[int(item["frame"])] = item["box"]
            matched = []
            for o in g_res["observations"]:
                if not (s_f <= o["frame"] <= e_f):
                    continue
                if t_boxes:
                    near = [fi for fi in t_boxes if abs(fi - o["frame"]) <= 6]
                    if near:
                        bf = min(near, key=lambda fi: abs(fi - o["frame"]))
                        if iou(o["box"], t_boxes[bf]) >= 0.30:
                            matched.append(o)
                else:
                    matched.append(o)
            by_tr = defaultdict(list)
            for o in matched:
                by_tr[o["track"]].append(o)
            best_len = max((len(v) for v in by_tr.values()), default=0)
            blocks = Counter(o.get("block_reason", "?") for o in matched)
            out.append({
                "event_id": ev_idx,
                "video": Path(man["video"]).name,
                "duration_s": round((e_f - s_f) / fps, 2),
                "matched_obs": len(matched),
                "tracks": len(by_tr),
                "best_track_obs": best_len,
                "verified_obs": sum(1 for o in matched if o["verified"]),
                "supported_obs": sum(1 for o in matched if o["reason"] == "supported"),
                "max_action": round(max((o["action"] for o in matched), default=0.0), 4),
                "max_motion": round(max((o["motion"] for o in matched if o["motion"] is not None), default=0.0), 4),
                "max_solo_votes": max((o.get("solo_votes", 0) for o in matched), default=0),
                "max_fast_votes": max((o.get("fast_votes", 0) for o in matched), default=0),
                "hit_red": any(o["level"] == "red" for o in matched),
                "hit_yellow": any(o["level"] in ("yellow", "red") for o in matched),
                "blocks": dict(blocks),
            })
            ev_idx += 1
    return out


def main() -> None:
    t0 = time.monotonic()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    for p in (WISEFT_DET, NEW_REVIEW_DET, SURF_P, AER_P, SEM_P, NORM_P):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required artifact: {p}")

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

    s_cache = extract_branch_cached(
        V10_DIR / "semantic_v10.cache.json", "semantic_v10", items,
        dict(detector_weights=SEM_DET, temporal_weights=SEM_P, confidence=0.18, tracking_confidence=0.06,
             cooperative=True, imgsz=640, tiled=True, tile_grid=2),
        device=device,
    )
    m_base_old = extract_branch_cached(
        V10_DIR / "motion_v10_base_oldrev.cache.json", "motion_v10_base_oldrev", items,
        dict(detector_weights=MOTION_DET, temporal_weights=SURF_P, aerial_weights=AER_P, normality_weights=NORM_P,
             review_weights=REVIEW_DET, pose_weights=POSE_ONNX, vessel_weights=VESSEL_DET,
             confidence=0.18, tracking_confidence=0.06, cooperative=True, imgsz=640, tiled=True,
             tile_grid=2, review_scale=3, temporal_weight=0.85),
        device=device,
    )
    m_base_new = extract_branch_cached(
        V10_DIR / "motion_v10_base_newrev.cache.json", "motion_v10_base_newrev", items,
        dict(detector_weights=MOTION_DET, temporal_weights=SURF_P, aerial_weights=AER_P, normality_weights=NORM_P,
             review_weights=NEW_REVIEW_DET, pose_weights=POSE_ONNX, vessel_weights=VESSEL_DET,
             confidence=0.18, tracking_confidence=0.06, cooperative=True, imgsz=640, tiled=True,
             tile_grid=2, review_scale=3, temporal_weight=0.85),
        device=device,
    )
    m_wf_new = extract_branch_cached(
        V10_DIR / "motion_v10_wiseft_newrev.cache.json", "motion_v10_wiseft_newrev", items,
        dict(detector_weights=WISEFT_DET, temporal_weights=SURF_P, aerial_weights=AER_P, normality_weights=NORM_P,
             review_weights=NEW_REVIEW_DET, pose_weights=POSE_ONNX, vessel_weights=VESSEL_DET,
             confidence=0.18, tracking_confidence=0.06, cooperative=True, imgsz=640, tiled=True,
             tile_grid=2, review_scale=3, temporal_weight=0.85),
        device=device,
    )

    s_rows = s_cache["rows"]
    mb_old, mb_new, mw_new = m_base_old["rows"], m_base_new["rows"], m_wf_new["rows"]

    parities = {
        "base_oldrev": check_parity(mb_old, recalibrate_evidence(mb_old, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True)),
        "base_newrev": check_parity(mb_new, recalibrate_evidence(mb_new, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True)),
        "wiseft_newrev": check_parity(mw_new, recalibrate_evidence(mw_new, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True)),
    }
    if max(parities.values()) >= 5e-4:
        raise RuntimeError(f"Parity failed: {parities}")

    mb_new_conf = enrich_evidence_with_confinement(mb_new)
    mw_new_conf = enrich_evidence_with_confinement(mw_new)

    pol_default = DualPolicy()
    subm_pol = SubmersionPolicy()
    cv_q95 = CrossVerifyPolicy(
        anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
        normal_damping=0.55, passive_guard=True, semantic_person_fallback=True,
    )

    arms = {
        "A0_v10_base_oldrev_raw": _eval_arm(mb_old, s_rows, labels, pol_default),
        "A1_v10_base_newrev_raw": _eval_arm(mb_new, s_rows, labels, pol_default),
        "A2_v10_wiseft_newrev_raw": _eval_arm(mw_new, s_rows, labels, pol_default),
        "A3_v10_base_newrev_full": _eval_arm(mb_new_conf, s_rows, labels, pol_default, cv=cv_q95, conf_on=True, sp=subm_pol, w_adapt=True),
        "A4_v10_wiseft_newrev_full": _eval_arm(mw_new_conf, s_rows, labels, pol_default, cv=cv_q95, conf_on=True, sp=subm_pol, w_adapt=True),
    }

    # Diagnostic-only Red threshold sensitivity (never used for selection!)
    diag_red_sensitivity = {
        "base_newrev_solo085_v8": _eval_arm(mb_new, s_rows, labels, DualPolicy(solo=0.85, votes=8)),
        "base_newrev_solo080_v8": _eval_arm(mb_new, s_rows, labels, DualPolicy(solo=0.80, votes=8)),
        "wiseft_newrev_solo085_v8": _eval_arm(mw_new, s_rows, labels, DualPolicy(solo=0.85, votes=8)),
        "wiseft_newrev_solo080_v8": _eval_arm(mw_new, s_rows, labels, DualPolicy(solo=0.80, votes=8)),
    }

    report = {
        "schema_version": "dual_v10_red_fix_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "thresholds_tuned_on_regression": False,
        "fallback_verified_scale": 0.95,
        "parity_max_abs_diff": parities,
        "obs_counts": {
            "base_oldrev": _obs_counts(mb_old),
            "base_newrev": _obs_counts(mb_new),
            "wiseft_newrev": _obs_counts(mw_new),
        },
        "arms": arms,
        "diagnostic_only_red_sensitivity": diag_red_sensitivity,
        "autopsy_9events": {
            "base_oldrev": _autopsy_events(manifest_rows, mb_old, s_rows, pol_default),
            "base_newrev": _autopsy_events(manifest_rows, mb_new, s_rows, pol_default),
            "wiseft_newrev": _autopsy_events(manifest_rows, mw_new, s_rows, pol_default),
        },
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    out_p = V10_DIR / "red_fix_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== OBS COUNTS (old vs fine-tuned yolo11s reviewer) ===")
    for k, v in report["obs_counts"].items():
        print(f"  {k:16s}: {v}", flush=True)
    print("\n=== 23-SEG REGRESSION (V10, fixed DualPolicy, NO tuning) ===")
    for k, r in arms.items():
        g = r["graded"]
        print(f"  {k:28s} | Y {g['yellow']['hits']}/9 {r['yellow_matched']} FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | R {g['red']['hits']}/9 {r['red_matched']} FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m)", flush=True)
    print("\n=== DIAGNOSTIC-ONLY RED SENSITIVITY ===")
    for k, r in diag_red_sensitivity.items():
        g = r["graded"]
        print(f"  {k:28s} | Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} | R {g['red']['hits']}/9 {r['red_matched']} FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m)", flush=True)


if __name__ == "__main__":
    main()
