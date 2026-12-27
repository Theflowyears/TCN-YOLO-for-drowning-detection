"""Zero-GPU comparative evaluation of Recommendations #1 & #2 on cached:
  1. R6-R8 13-video strictly OOF benchmark (outputs/experiments/dual_v10/r6_r8_e2e/caches/)
  2. 23-segment historical maritime regression (outputs/experiments/dual_v10/*.cache.json)

Fixed DualPolicy(), zero threshold tuning, zero GPU jobs.
Writes outputs/experiments/dual_v10/r6_r8_e2e/synergy_v10_plus_report.json.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.evaluation.graded import measure
from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, decide
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.v10_eval_r6_r8_long_videos import build_video_specs
from scripts.v4_oof_calibration_and_ablation import compact_branch

V10_DIR = ROOT / "outputs/experiments/dual_v10"
E2E_DIR = V10_DIR / "r6_r8_e2e"
CACHE_DIR = E2E_DIR / "caches"


def _split_submersion(res: dict) -> tuple[dict, list[dict]]:
    subm_reasons = {"submersion_watch", "prolonged_submersion"}
    normal_events = [e for e in res["events"] if e.get("reason") not in subm_reasons]
    subm_events = [e for e in res["events"] if e.get("reason") in subm_reasons]
    return {"events": normal_events, "observations": res["observations"]}, subm_events


def _median_or_none(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 2) if vals else None


def _eval_r6_r8_arm(
    specs: list[dict],
    m_by_stem: dict[str, dict],
    m_conf_by_stem: dict[str, dict],
    s_by_stem: dict[str, dict],
    policy: DualPolicy,
    *,
    mode: str = "joint",
    decouple: bool = False,
    passive_dual: bool = False,
    cv: CrossVerifyPolicy | None = None,
    conf_on: bool = False,
    sp: SubmersionPolicy | None = None,
    w_adapt: bool = False,
) -> dict:
    rows_std = []
    per_video = {}
    tot_dec_frames = tot_passive_frames = tot_prog_obs = 0
    subm_agg: Counter[str] = Counter()
    subm_neg_y = subm_neg_r = 0
    r_reason_cnt: Counter[str] = Counter()
    y_reason_cnt: Counter[str] = Counter()
    y_lats: list[float] = []
    r_lats: list[float] = []
    comb_tot = comb_y = comb_r = t1_tot = t1_y = t1_r = 0

    for spec in specs:
        stem = spec["stem"]
        md = m_conf_by_stem[stem] if conf_on else m_by_stem[stem]
        sd = s_by_stem[stem]
        fps = float(md["fps"])
        fc = int(md["frame_count"])
        if conf_on:
            tot_prog_obs += sum(1 for o in md["evidence"] if o.get("is_progressing_swimmer"))

        if mode == "motion":
            res = decide(associate(md["evidence"], []), fps, fc, policy, vessel_context=True)
        elif mode == "semantic":
            res = decide(associate([], sd["evidence"]), fps, fc, policy, semantic_internal=True, vessel_context=True)
        else:
            res = decide(
                associate(md["evidence"], sd["evidence"]), fps, fc, policy,
                vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
                submersion=sp, water_adaptive=w_adapt,
                decouple_fast_review=decouple, passive_dual_confirm=passive_dual,
            )

        dec_f = sum(1 for o in res["observations"] if o.get("fast_review_decoupled")) if decouple else 0
        pas_f = sum(1 for o in res["observations"] if o.get("passive_dual_support")) if passive_dual else 0
        tot_dec_frames += dec_f
        tot_passive_frames += pas_f
        for ev in res["events"]:
            if ev["level"] == "yellow":
                y_reason_cnt[ev.get("reason", "?")] += 1
            elif ev["level"] == "red":
                r_reason_cnt[ev.get("reason", "?")] += 1

        clean_graded, subm_events = _split_submersion(res)
        s_stats = dict(res.get("submersion_stats", {}))
        for sk, sv in s_stats.items():
            subm_agg[sk] += int(sv)

        row_std = {
            "video_sha256": spec["video_sha256"],
            "start_frame": spec["start_frame"],
            "end_frame": spec["end_frame"],
            "fps": fps,
            "frame_count": fc,
            "events": spec["events"],
            "event_targets": spec["event_targets"],
            "group": spec["source_group"],
            "tier": spec["tier"],
            "is_pure_negative": spec["is_pure_negative"],
            "graded": clean_graded,
        }
        rows_std.append(row_std)

        v_my = measure([row_std], "yellow")
        v_mr = measure([row_std], "red")
        v_subm_y = sum(1 for e in subm_events if e["level"] == "yellow")
        v_subm_r = sum(1 for e in subm_events if e["level"] == "red")
        if spec["is_pure_negative"]:
            subm_neg_y += v_subm_y
            subm_neg_r += v_subm_r

        ev_details = []
        for ei, em in enumerate(spec["event_meta"]):
            sf, ef = em["start_frame"], em["end_frame"]
            lcx, lcy = em["last_centroid"]
            win_end = min(fc, ef + int(round(35.0 * fps)))
            hy_iou = ei in v_my["matched_indices"]
            hr_iou = ei in v_mr["matched_indices"]
            hy_lat = round(float(v_my["matched_indices"][ei]), 2) if hy_iou else None
            hr_lat = round(float(v_mr["matched_indices"][ei]), 2) if hr_iou else None
            hy_subm = hr_subm = False
            for se in subm_events:
                if not (sf <= se["frame"] <= win_end):
                    continue
                pp = se.get("projected_point")
                if pp and math.hypot(float(pp[0]) - lcx, float(pp[1]) - lcy) <= 0.15:
                    if se["level"] == "yellow" and not hy_subm:
                        hy_subm = True
                        hy_lat = hy_lat if hy_lat is not None else round((se["frame"] - sf) / fps, 2)
                    if se["level"] == "red" and not hr_subm:
                        hr_subm = True
                        hr_lat = hr_lat if hr_lat is not None else round((se["frame"] - sf) / fps, 2)
            hy = hy_iou or hy_subm
            hr = hr_iou or hr_subm
            comb_tot += 1
            comb_y += int(hy)
            comb_r += int(hr)
            if hy and hy_lat is not None:
                y_lats.append(hy_lat)
            if hr and hr_lat is not None:
                r_lats.append(hr_lat)
            if spec["tier"] == "double_unseen":
                t1_tot += 1
                t1_y += int(hy)
                t1_r += int(hr)
            ev_details.append({
                "track": em["track_id"],
                "yellow_iou": hy_iou,
                "red_iou": hr_iou,
                "red_latency_s": hr_lat,
                "yellow_latency_s": hy_lat,
            })

        per_video[stem] = {
            "tier": spec["tier"],
            "duration_s": spec["duration_s"],
            "is_pure_negative": spec["is_pure_negative"],
            "events": len(spec["events"]),
            "yellow_hits": v_my["hits"],
            "red_hits": v_mr["hits"],
            "yellow_fa": v_my["false_alerts"],
            "red_fa": v_mr["false_alerts"],
            "submersion_yellow_alerts": v_subm_y,
            "submersion_red_alerts": v_subm_r,
            "submersion_stats": s_stats,
            "submersion_events": subm_events,
            "event_details": ev_details,
        }

    t1_rows = [r for r in rows_std if r["tier"] == "double_unseen"]
    neg_rows = [r for r in rows_std if r["is_pure_negative"]]
    neg_dur_min = sum(r["frame_count"] / r["fps"] for r in neg_rows) / 60.0
    neg_my = measure(neg_rows, "yellow")
    neg_mr = measure(neg_rows, "red")
    return {
        "overall_strict_iou": compact_branch({"yellow": measure(rows_std, "yellow"), "red": measure(rows_std, "red")}),
        "tier1_double_unseen_strict_iou": compact_branch({"yellow": measure(t1_rows, "yellow"), "red": measure(t1_rows, "red")}),
        "pure_negative": {
            "duration_min": round(neg_dur_min, 2),
            "yellow_fa": neg_my["false_alerts"],
            "yellow_fa_per_min": round(neg_my["false_per_minute"], 3),
            "red_fa": neg_mr["false_alerts"],
            "red_fa_per_min": round(neg_mr["false_per_minute"], 3),
            "submersion_yellow_fa": subm_neg_y,
            "submersion_red_fa": subm_neg_r,
        },
        "combined": {
            "events": comb_tot,
            "yellow_hits": comb_y,
            "red_hits": comb_r,
            "tier1_events": t1_tot,
            "tier1_yellow_hits": t1_y,
            "tier1_red_hits": t1_r,
            "median_yellow_latency_s": _median_or_none(y_lats),
            "median_red_latency_s": _median_or_none(r_lats),
        },
        "diagnostics": {
            "decoupled_frames": tot_dec_frames,
            "passive_dual_frames": tot_passive_frames,
            "confinement_progressing_obs": tot_prog_obs,
            "yellow_by_reason": dict(y_reason_cnt),
            "red_by_reason": dict(r_reason_cnt),
            "submersion_stats": dict(subm_agg),
        },
        "per_video": per_video,
    }


def _eval_23seg(ms, ss, labels, policy, *, decouple=False, passive_dual=False, cv=None, conf_on=False, sp=None, w_adapt=False) -> dict:
    rows = []
    r_rsn: Counter[str] = Counter()
    subm_agg: Counter[str] = Counter()
    for a, b in zip(ms, ss, strict=True):
        meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
        meta["motion_result"] = decide(
            associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy,
            vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
            submersion=sp, water_adaptive=w_adapt,
            decouple_fast_review=decouple, passive_dual_confirm=passive_dual,
        )
        meta["semantic_result"] = decide(
            associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy,
            semantic_internal=True, vessel_context=True,
        )
        g = decide(
            associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy,
            vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
            submersion=sp, water_adaptive=w_adapt,
            decouple_fast_review=decouple, passive_dual_confirm=passive_dual,
        )
        for ev in g["events"]:
            if ev["level"] == "red":
                r_rsn[ev.get("reason", "?")] += 1
        for sk, sv in g.get("submersion_stats", {}).items():
            subm_agg[sk] += int(sv)
        clean_g, _ = _split_submersion(g)
        meta["graded"] = clean_g
        rows.append(meta)
    sc = score_dual_predictions({"rows": rows}, labels)
    return {
        "graded": compact_branch(sc["graded"]),
        "yellow_matched": sorted(sc["graded"]["yellow"]["matched_indices"].keys()),
        "red_matched": sorted(sc["graded"]["red"]["matched_indices"].keys()),
        "red_by_reason": dict(r_rsn),
        "submersion_stats": dict(subm_agg),
    }


def main() -> None:
    specs = build_video_specs()
    m_by_stem = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_motion.json").read_text(encoding="utf-8")) for s in specs}
    s_by_stem = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_semantic.json").read_text(encoding="utf-8")) for s in specs}
    m_conf_by_stem = {k: enrich_evidence_with_confinement([v])[0] for k, v in m_by_stem.items()}

    policy = DualPolicy()
    cv_q95 = CrossVerifyPolicy(
        anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
        normal_damping=0.55, passive_guard=True, semantic_person_fallback=False,
    )
    sp = SubmersionPolicy()

    r6_r8_arms = {
        "E0_baseline_coupled": _eval_r6_r8_arm(specs, m_by_stem, m_conf_by_stem, s_by_stem, policy),
        "E1_decouple_only": _eval_r6_r8_arm(specs, m_by_stem, m_conf_by_stem, s_by_stem, policy, decouple=True),
        "E3_decouple_cv_conf_subm_v2": _eval_r6_r8_arm(
            specs, m_by_stem, m_conf_by_stem, s_by_stem, policy,
            decouple=True, cv=cv_q95, conf_on=True, sp=sp, w_adapt=True,
        ),
        "E6_synergy_passive_no_subm": _eval_r6_r8_arm(
            specs, m_by_stem, m_conf_by_stem, s_by_stem, policy,
            decouple=True, passive_dual=True, cv=cv_q95, conf_on=True, sp=None, w_adapt=True,
        ),
        "E7_full_v10_plus": _eval_r6_r8_arm(
            specs, m_by_stem, m_conf_by_stem, s_by_stem, policy,
            decouple=True, passive_dual=True, cv=cv_q95, conf_on=True, sp=sp, w_adapt=True,
        ),
        "E4_motion_only": _eval_r6_r8_arm(specs, m_by_stem, m_conf_by_stem, s_by_stem, policy, mode="motion"),
        "E5_semantic_only": _eval_r6_r8_arm(specs, m_by_stem, m_conf_by_stem, s_by_stem, policy, mode="semantic"),
    }

    # 23-segment historical maritime regression check
    man23 = read_manifest(ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json", graded=True)
    labels23 = [
        dict(video_sha256=r["video_sha256"], start_frame=r.get("start_frame", 0), end_frame=r.get("end_frame"),
             events=r["events"], event_targets=r.get("event_targets", []), group=r["group"])
        for r in man23
    ]
    s23 = json.loads((V10_DIR / "semantic_v10.cache.json").read_text(encoding="utf-8"))["rows"]
    m23_base = enrich_evidence_with_confinement(json.loads((V10_DIR / "motion_v10_base_newrev.cache.json").read_text(encoding="utf-8"))["rows"])
    m23_wf = enrich_evidence_with_confinement(json.loads((V10_DIR / "motion_v10_wiseft_newrev.cache.json").read_text(encoding="utf-8"))["rows"])

    maritime23 = {
        "base_newrev_E6": _eval_23seg(m23_base, s23, labels23, policy, decouple=True, passive_dual=True, cv=cv_q95, conf_on=True, sp=None, w_adapt=True),
        "base_newrev_E7": _eval_23seg(m23_base, s23, labels23, policy, decouple=True, passive_dual=True, cv=cv_q95, conf_on=True, sp=sp, w_adapt=True),
        "wiseft_newrev_E6": _eval_23seg(m23_wf, s23, labels23, policy, decouple=True, passive_dual=True, cv=cv_q95, conf_on=True, sp=None, w_adapt=True),
        "wiseft_newrev_E7": _eval_23seg(m23_wf, s23, labels23, policy, decouple=True, passive_dual=True, cv=cv_q95, conf_on=True, sp=sp, w_adapt=True),
    }

    report = {
        "schema_version": "dual_v10_plus_synergy_subm_fix_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "oof_strict": True,
        "thresholds_tuned": False,
        "r6_r8_arms": r6_r8_arms,
        "maritime_23seg": maritime23,
    }
    out_p = E2E_DIR / "synergy_v10_plus_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    tot_ev = sum(len(s["events"]) for s in specs)
    print("=== R6-R8 13-VIDEO STRICT OOF COMPARISON (fixed DualPolicy, ZERO tuning) ===")
    for name, r in r6_r8_arms.items():
        ov = r["overall_strict_iou"]
        t1 = r["tier1_double_unseen_strict_iou"]
        pn = r["pure_negative"]
        cm = r["combined"]
        dg = r["diagnostics"]
        print(
            f"  {name:28s} | Y {ov['yellow']['hits']}/{tot_ev} FA={ov['yellow']['false_alerts']:3d} | "
            f"R {ov['red']['hits']}/{tot_ev} ({ov['red']['recall']*100:4.1f}%) FA={ov['red']['false_alerts']:2d} ({ov['red']['false_per_minute']:4.2f}/m) | "
            f"T1 R {t1['red']['hits']}/6 FA={t1['red']['false_alerts']:2d} | "
            f"NegFA Y={pn['yellow_fa']:2d}({pn['yellow_fa_per_min']:5.2f}/m) R={pn['red_fa']}({pn['red_fa_per_min']:.2f}/m) submY/R={pn['submersion_yellow_fa']}/{pn['submersion_red_fa']} | "
            f"latR={cm['median_red_latency_s']} | r_rsn={dg['red_by_reason']}"
        )

    print("\n=== E7 PER-VIDEO POS EVENTS (vs E0 / E3 / E5) ===")
    for s in specs:
        stem = s["stem"]
        if s["is_pure_negative"]:
            continue
        for ei, ev in enumerate(r6_r8_arms["E7_full_v10_plus"]["per_video"][stem]["event_details"]):
            e0 = r6_r8_arms["E0_baseline_coupled"]["per_video"][stem]["event_details"][ei]
            e3 = r6_r8_arms["E3_decouple_cv_conf_subm_v2"]["per_video"][stem]["event_details"][ei]
            e5 = r6_r8_arms["E5_semantic_only"]["per_video"][stem]["event_details"][ei]
            print(f"  {stem:6s} {ev['track']} | E0={str(e0['red_iou']):5s}({e0['red_latency_s']}) | E3={str(e3['red_iou']):5s}({e3['red_latency_s']}) | E7={str(ev['red_iou']):5s}({ev['red_latency_s']}) | E5={str(e5['red_iou']):5s}({e5['red_latency_s']})")

    print("\n=== E7 SUBMERSION & ub7_07 / ub8_06 AUDIT ===")
    for stem in ("ub7_07", "ub8_06", "ud_12", "ub7_08", "ub7_02", "ud_01", "ud_02"):
        v = r6_r8_arms["E7_full_v10_plus"]["per_video"][stem]
        print(f"  {stem:6s}: FA Y/R={v['yellow_fa']:3d}/{v['red_fa']:2d} | submY/R={v['submersion_yellow_alerts']}/{v['submersion_red_alerts']} | stats={v['submersion_stats']}")

    print("\n=== 23-SEG HISTORICAL MARITIME CHECK ===")
    for k, r in maritime23.items():
        g = r["graded"]
        print(f"  {k:20s} | Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | R {g['red']['hits']}/9 {r['red_matched']} FA={g['red']['false_alerts']} ({g['red']['false_per_minute']:.2f}/m) | r_rsn={r['red_by_reason']} | subm={r['submersion_stats']}")

    print(f"\nSaved: {out_p}")


if __name__ == "__main__":
    main()
