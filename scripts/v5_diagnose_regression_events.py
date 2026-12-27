"""Exact per-event forensic bottleneck diagnosis on the 23 historical regression videos.

Pure CPU analysis over cached V5 motion, V4 semantic, and dual_v2 reference reports.
Writes strictly to outputs/experiments/dual_v5/event_diagnosis.json.
Does NOT modify any weights, configs, or caches.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.evaluation.video_alerts import interpolate_box
from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, decide, fuse
from drone_rescue.tracking.geometry import iou
from scripts.run_joint_video import read_manifest
from scripts.v4_oof_calibration_and_ablation import recalibrate_evidence

V2_REP = ROOT / "outputs/experiments/dual_v2/report.json"
V4_OUT = ROOT / "outputs/experiments/dual_v4"
V5_OUT = ROOT / "outputs/experiments/dual_v5"


def _match_obs(obs_list: list[dict], l: int, u: int, targets: list) -> list[dict]:
    matched = []
    for o in obs_list:
        f = o["frame"]
        if not (l <= f < u):
            continue
        gt = interpolate_box(targets, f)
        if gt is not None and iou(o["box"], gt) >= 0.30:
            matched.append(o)
    return matched


def _max_rolling_red_votes(matched_a: list[dict], thr: float = 0.85) -> int:
    by_track: dict[str, list[dict]] = defaultdict(list)
    for o in matched_a:
        by_track[str(o["track"])].append(o)
    best = 0
    for rows in by_track.values():
        rows.sort(key=lambda r: r["frame"])
        q = deque(maxlen=12)
        for r in rows:
            ok = bool(r.get("verified") is True and r.get("reason") == "supported" and r["risk"] >= thr)
            q.append(ok)
            best = max(best, sum(q))
    return best


def _diagnose_false_alarms(rows: list[dict], labels: list[dict], policy: DualPolicy, cv: CrossVerifyPolicy | None) -> dict:
    reason_cnt = Counter()
    kind_cnt = Counter()
    by_group = Counter()
    by_reason_kind = Counter()

    for m_row, s_row, lbl in zip(rows["motion"], rows["semantic"], labels, strict=True):
        fps = m_row["fps"]
        count = m_row["frame_count"]
        res = decide(associate(m_row["evidence"], s_row["evidence"]), fps, count, policy, vessel_context=True, cross_verify=cv)
        ev_spans = lbl["events"]
        ev_tgts = lbl.get("event_targets", [])
        # Map frame -> list of GT boxes for active events
        obs_by_f_t = {(o["frame"], o["track"]): o for o in res["observations"]}
        for ev in res["events"]:
            if ev["level"] != "yellow":
                continue
            f = ev["frame"]
            t = ev["track"]
            obs = obs_by_f_t.get((f, t))
            in_any_span = any(l <= f < u for l, u in ev_spans)
            hit_gt = False
            if in_any_span and obs is not None:
                for (l, u), tgt in zip(ev_spans, ev_tgts, strict=True):
                    if l <= f < u:
                        gt = interpolate_box(tgt, f)
                        if gt is not None and iou(obs["box"], gt) >= 0.30:
                            hit_gt = True
                            break
            if hit_gt:
                continue
            kind = "wrong_target" if in_any_span else "outside"
            reason = ev["reason"]
            kind_cnt[kind] += 1
            reason_cnt[reason] += 1
            by_group[lbl["group"]] += 1
            by_reason_kind[f"{reason}:{kind}"] += 1

    return {
        "total_non_hit_yellow_events": sum(kind_cnt.values()),
        "by_kind": dict(kind_cnt),
        "by_reason": dict(reason_cnt),
        "by_reason_and_kind": dict(by_reason_kind),
        "top_groups": dict(by_group.most_common(8)),
    }


def main() -> None:
    manifest_rows = read_manifest(ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json", graded=True)
    v2_rep = json.loads(V2_REP.read_text(encoding="utf-8"))
    v5_rep = json.loads((V5_OUT / "experiment_report.json").read_text(encoding="utf-8"))
    v4_ab = json.loads((V4_OUT / "ablation_report.json").read_text(encoding="utf-8"))

    m_orig = json.loads((V5_OUT / "motion_v5.cache.json").read_text(encoding="utf-8"))["rows"]
    s_orig = json.loads((V4_OUT / "semantic_v4.cache.json").read_text(encoding="utf-8"))["rows"]

    am, bm = v5_rep["calibrations_oof_only"]["V5b_platt"]
    as_, bs = v5_rep["calibrations_oof_only"]["semantic_platt"]
    rc = v4_ab["normality_recenter"]

    m_c1 = recalibrate_evidence(
        m_orig, t_old=1.0, a_new=am, b_new=bm, is_motion=True,
        anom_center_old=rc["score_center_q85"], anom_center_new=rc["score_center_q95"], anom_scale=rc["score_scale"],
    )
    m_c0 = recalibrate_evidence(
        m_orig, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True,
        anom_center_old=rc["score_center_q85"], anom_center_new=rc["score_center_q95"], anom_scale=rc["score_scale"],
    )
    s_c1 = recalibrate_evidence(s_orig, t_old=2.50, a_new=as_, b_new=bs, is_motion=False)
    s_c0 = recalibrate_evidence(s_orig, t_old=2.50, a_new=1.0, b_new=0.0, is_motion=False)

    # Index dual_v2 events for direct comparison
    v2_ev_map = {
        (e["video_sha256"], tuple(e["source_frames"])): e
        for e in v2_rep["events"]
    }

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

    events_out = []
    bottleneck_cnt = Counter()
    ev_global_idx = 0
    for r, ma, sa, mc0, sc0 in zip(manifest_rows, m_c1, s_c1, m_c0, s_c0, strict=True):
        fps = ma["fps"]
        start_f = r.get("start_frame", 0)
        ev_spans = r["events"]
        ev_tgts = r.get("event_targets", [])
        if not ev_spans:
            continue

        # Run associate() once for stable AB overlap checks
        paired = list(associate(ma["evidence"], sa["evidence"]))
        for (l, u), tgt in zip(ev_spans, ev_tgts, strict=True):
            src_span = (start_f + l, start_f + u)
            v2e = v2_ev_map.get((r["video_sha256"], src_span), {})

            matched_a = _match_obs(ma["evidence"], l, u, tgt)
            matched_b = _match_obs(sa["evidence"], l, u, tgt)
            matched_a_c0 = _match_obs(mc0["evidence"], l, u, tgt)
            matched_b_c0 = _match_obs(sc0["evidence"], l, u, tgt)

            stable_ab_frames = 0
            fast_dual_frames = 0
            for a, b, status, _ in paired:
                if status != "stable" or a is None or b is None:
                    continue
                f = a["frame"]
                if not (l <= f < u):
                    continue
                gt = interpolate_box(tgt, f)
                if gt is None or iou(a["box"], gt) < 0.30:
                    continue
                stable_ab_frames += 1
                ver = a.get("verified") is True and a.get("reason") == "supported"
                val_b = b.get("valid_steps", 0) >= 8 and b.get("reason") == "supported"
                if ver and val_b:
                    pa = a["risk"]
                    pb = b["action"]
                    if min(pa, pb) >= 0.75 and fuse(pa, pb, 0.70) >= 0.80:
                        fast_dual_frames += 1

            a_by_f = defaultdict(list)
            for o in matched_a:
                a_by_f[o["frame"]].append(o)
            a_tracks = Counter(str(o["track"]) for o in matched_a)
            b_tracks = Counter(str(o["track"]) for o in matched_b)
            reasons = Counter(o["reason"] for o in matched_a)
            supported_f = len({o["frame"] for o in matched_a if o["reason"] == "supported"})
            verified_f = len({o["frame"] for o in matched_a if o.get("verified") is True and o["reason"] == "supported"})
            vessel_f = len({o["frame"] for o in matched_a if o.get("vessel")})

            win_vals = [o["window"] for o in matched_a]
            act_vals = [o["action"] for o in matched_a]
            ver_risks = [o["risk"] for o in matched_a if o.get("verified") is True and o["reason"] == "supported"]
            act_c0 = [o["action"] for o in matched_a_c0]
            ver_c0 = [o["risk"] for o in matched_a_c0 if o.get("verified") is True and o["reason"] == "supported"]
            sem_acts = [o["action"] for o in matched_b]
            anom_vals = [o["anomaly"] for o in matched_a if o.get("anomaly") is not None]
            low_m_vals = [bool(o.get("low_motion")) for o in matched_a]

            max_act = float(max(act_vals)) if act_vals else 0.0
            max_ver = float(max(ver_risks)) if ver_risks else None
            max_sem = float(max(sem_acts)) if sem_acts else 0.0
            y_ge60 = len({o["frame"] for o in matched_a if o.get("verified") is True and o["reason"] == "supported" and o["risk"] >= 0.60})
            r_ge85 = len({o["frame"] for o in matched_a if o.get("verified") is True and o["reason"] == "supported" and o["risk"] >= 0.85})
            max_votes = _max_rolling_red_votes(matched_a, 0.85)
            v2_max_act = float(v2e.get("max_action") or 0.0)
            v2_max_ver = v2e.get("max_verified_risk")

            # Primary causal bottleneck classification
            if len(a_by_f) < 3 and len({o["frame"] for o in matched_b}) < 3:
                tag = "detector_or_tracker_miss"
            elif len(a_by_f) >= 8 and verified_f < 8 and (max_act >= 0.60 or v2_max_act >= 0.60):
                tag = "person_review_blocked"
            elif (max_ver is not None and max_ver >= 0.85) or r_ge85 >= 4:
                tag = "track_fragmentation_or_short_persistence" if max_votes < 8 else "normality_or_vessel_blocked"
            elif verified_f >= 8:
                tag = "tcn_and_semantic_score_too_low"
            else:
                tag = "short_event_or_insufficient_verified_frames"

            bottleneck_cnt[tag] += 1
            rec = {
                "event_idx": ev_global_idx,
                "group": r["group"],
                "video_sha256": r["video_sha256"][:16],
                "source_frames": list(src_span),
                "duration_sec": round((u - l) / fps, 2),
                "sampled_frames_in_event": int(round((u - l) * 10.0 / fps)),
                "branch_a_matched_frames": len(a_by_f),
                "branch_a_distinct_tracks": len(a_tracks),
                "branch_a_longest_track_frames": max(a_tracks.values(), default=0),
                "branch_b_matched_frames": len({o["frame"] for o in matched_b}),
                "branch_b_distinct_tracks": len(b_tracks),
                "stable_ab_matched_frames": stable_ab_frames,
                "supported_frames": supported_f,
                "verified_frames": verified_f,
                "blocked_reasons": {k: reasons[k] for k in ("unconfirmed", "weak_only", "unverified_person") if reasons[k]},
                "vessel_overlap_frames": vessel_f,
                "c1_platt": {
                    "v5_max_window": round(float(max(win_vals)), 4) if win_vals else None,
                    "v5_p90_window": round(float(np.quantile(win_vals, 0.90)), 4) if win_vals else None,
                    "v5_max_action": round(max_act, 4),
                    "v5_max_verified_risk": round(max_ver, 4) if max_ver is not None else None,
                    "sem_v4_max_action": round(max_sem, 4),
                    "sem_v4_p90_action": round(float(np.quantile(sem_acts, 0.90)), 4) if sem_acts else None,
                    "yellow_frames_ge60": y_ge60,
                    "red_solo_frames_ge85": r_ge85,
                    "max_single_track_red_votes": max_votes,
                    "fast_dual_frames": fast_dual_frames,
                },
                "c0_raw_T1": {
                    "v5_max_action": round(float(max(act_c0)), 4) if act_c0 else 0.0,
                    "v5_max_verified_risk": round(float(max(ver_c0)), 4) if ver_c0 else None,
                },
                "dual_v2_ref": {
                    "yellow_delay": v2e.get("yellow_delay"),
                    "max_action": round(v2_max_act, 4),
                    "max_verified_risk": round(float(v2_max_ver), 4) if v2_max_ver is not None else None,
                    "red_outcome": v2e.get("red_outcome"),
                },
                "anomaly_q95": {
                    "median": round(float(np.median(anom_vals)), 4) if anom_vals else None,
                    "max": round(float(max(anom_vals)), 4) if anom_vals else None,
                    "low_motion_frac": round(float(np.mean(low_m_vals)), 3) if low_m_vals else None,
                },
                "primary_bottleneck": tag,
            }
            events_out.append(rec)
            ev_global_idx += 1

    policy = DualPolicy()
    cv_q95 = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=0.95, normal_damping=0.55, passive_guard=True)
    fa_a0 = _diagnose_false_alarms({"motion": m_c1, "semantic": s_c1}, labels, policy, None)
    fa_a3 = _diagnose_false_alarms({"motion": m_c1, "semantic": s_c1}, labels, policy, cv_q95)

    out = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_events": len(events_out),
        "bottleneck_counts": dict(bottleneck_cnt),
        "events": events_out,
        "false_alarm_breakdown_C1_A0": fa_a0,
        "false_alarm_breakdown_C1_A3_q95": fa_a3,
    }
    (V5_OUT / "event_diagnosis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print("=== 9-EVENT BOTTLENECK DIAGNOSIS (V5 C1_balanced_platt vs dual_v2) ===")
    print(f"{'Idx':>3s} {'Group':26s} {'Dur':>5s} {'A_fr(trk)':>10s} {'Ver':>3s} {'V5_maxV':>7s} {'V2_maxV':>7s} {'Sem':>5s} {'Anom':>5s} {'Votes':>5s} {'Bottleneck'}")
    for e in events_out:
        v5v = f"{e['c1_platt']['v5_max_verified_risk']:.3f}" if e["c1_platt"]["v5_max_verified_risk"] is not None else " None"
        v2v = f"{e['dual_v2_ref']['max_verified_risk']:.3f}" if e["dual_v2_ref"]["max_verified_risk"] is not None else " None"
        an = f"{e['anomaly_q95']['median']:.3f}" if e["anomaly_q95"]["median"] is not None else " None"
        print(
            f"{e['event_idx']:3d} {e['group']:26s} {e['duration_sec']:4.1f}s "
            f"{e['branch_a_matched_frames']:3d}({e['branch_a_distinct_tracks']:2d}t) "
            f"{e['verified_frames']:3d} {v5v:>7s} {v2v:>7s} {e['c1_platt']['sem_v4_max_action']:.3f} "
            f"{an:>5s} {e['c1_platt']['max_single_track_red_votes']:5d} {e['primary_bottleneck']}"
        )
    print("\nBottleneck counts:", dict(bottleneck_cnt))
    print("Yellow FA breakdown (C1 / A0_no_cv):", json.dumps(fa_a0, ensure_ascii=False))
    print("Yellow FA breakdown (C1 / A3_q95):", json.dumps(fa_a3, ensure_ascii=False))


if __name__ == "__main__":
    main()
