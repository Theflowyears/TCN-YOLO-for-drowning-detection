"""Zero-GPU check comparing decouple_fast_review=False vs True on cached V10 23-segment regression.

Reads existing caches in outputs/experiments/dual_v10/:
  - semantic_v10.cache.json
  - motion_v10_base_oldrev.cache.json
  - motion_v10_base_newrev.cache.json
  - motion_v10_wiseft_newrev.cache.json

Writes outputs/experiments/dual_v10/decouple_23seg_report.json.
Zero threshold tuning; fixed DualPolicy().
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, decide
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from drone_rescue.tracking.geometry import iou
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.v4_oof_calibration_and_ablation import compact_branch

V10_DIR = ROOT / "outputs/experiments/dual_v10"


def _eval_arm(
    ms: list[dict],
    ss: list[dict],
    labels: list[dict],
    policy: DualPolicy,
    *,
    decouple: bool,
    cv: CrossVerifyPolicy | None = None,
    conf_on: bool = False,
    sp: SubmersionPolicy | None = None,
    w_adapt: bool = False,
) -> dict:
    eval_rows = []
    decoupled_frames = 0
    red_by_reason: Counter[str] = Counter()
    yellow_by_reason: Counter[str] = Counter()
    for a, b in zip(ms, ss, strict=True):
        meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
        meta["motion_result"] = decide(
            associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy,
            vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
            submersion=sp, water_adaptive=w_adapt, decouple_fast_review=decouple,
        )
        meta["semantic_result"] = decide(
            associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy,
            semantic_internal=True, vessel_context=True,
        )
        g_res = decide(
            associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy,
            vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
            submersion=sp, water_adaptive=w_adapt, decouple_fast_review=decouple,
        )
        if decouple:
            decoupled_frames += sum(1 for o in g_res["observations"] if o.get("fast_review_decoupled"))
        for ev in g_res["events"]:
            if ev["level"] == "red":
                red_by_reason[ev["reason"]] += 1
            elif ev["level"] == "yellow":
                yellow_by_reason[ev["reason"]] += 1
        meta["graded"] = g_res
        eval_rows.append(meta)
    sc = score_dual_predictions({"rows": eval_rows}, labels)
    return {
        "graded": compact_branch(sc["graded"]),
        "motion": compact_branch(sc["motion_result"]),
        "semantic": compact_branch(sc["semantic_result"]),
        "yellow_matched": sorted(sc["graded"]["yellow"]["matched_indices"].keys()),
        "red_matched": sorted(sc["graded"]["red"]["matched_indices"].keys()),
        "decoupled_frames": decoupled_frames,
        "red_by_reason": dict(red_by_reason),
        "yellow_by_reason": dict(yellow_by_reason),
    }


def _per_event_decouple(manifest, ms, ss, policy, *, cv=None, conf_on=False, w_adapt=False) -> list[dict]:
    out = []
    ev_idx = 0
    for man, ma, sb in zip(manifest, ms, ss, strict=True):
        evs = man.get("events") or []
        tgs = man.get("event_targets") or []
        if not evs:
            continue
        r_off = decide(
            associate(ma["evidence"], sb["evidence"]), ma["fps"], ma["frame_count"], policy,
            vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
            water_adaptive=w_adapt, decouple_fast_review=False, explain=True,
        )
        r_on = decide(
            associate(ma["evidence"], sb["evidence"]), ma["fps"], ma["frame_count"], policy,
            vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
            water_adaptive=w_adapt, decouple_fast_review=True, explain=True,
        )
        for k, ev in enumerate(evs):
            sf, ef = int(ev[0]), int(ev[1])
            tg = tgs[k] if k < len(tgs) else []
            t_boxes = {int(f): b for f, b in tg} if isinstance(tg, list) else {}

            def _ev_stats(res):
                matched = []
                for o in res["observations"]:
                    if not (sf <= o["frame"] < ef):
                        continue
                    if t_boxes:
                        near = [fi for fi in t_boxes if abs(fi - o["frame"]) <= 6]
                        if not near or iou(o["box"], t_boxes[min(near, key=lambda fi: abs(fi - o["frame"]))]) < 0.30:
                            continue
                    matched.append(o)
                return {
                    "hit_yellow": any(o["level"] in ("yellow", "red") for o in matched),
                    "hit_red": any(o["level"] == "red" for o in matched),
                    "max_fast_votes": max((o.get("fast_votes", 0) for o in matched), default=0),
                    "max_solo_votes": max((o.get("solo_votes", 0) for o in matched), default=0),
                    "decoupled_obs": sum(1 for o in matched if o.get("fast_review_decoupled")),
                }

            out.append({
                "event_id": ev_idx,
                "video": Path(man["video"]).name,
                "off": _ev_stats(r_off),
                "on": _ev_stats(r_on),
            })
            ev_idx += 1
    return out


def main() -> None:
    manifest_rows = read_manifest(ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json", graded=True)
    labels = [
        dict(video_sha256=r["video_sha256"], start_frame=r.get("start_frame", 0), end_frame=r.get("end_frame"),
             events=r["events"], event_targets=r.get("event_targets", []), group=r["group"])
        for r in manifest_rows
    ]
    s_rows = json.loads((V10_DIR / "semantic_v10.cache.json").read_text(encoding="utf-8"))["rows"]
    caches = {
        "base_oldrev": json.loads((V10_DIR / "motion_v10_base_oldrev.cache.json").read_text(encoding="utf-8"))["rows"],
        "base_newrev": json.loads((V10_DIR / "motion_v10_base_newrev.cache.json").read_text(encoding="utf-8"))["rows"],
        "wiseft_newrev": json.loads((V10_DIR / "motion_v10_wiseft_newrev.cache.json").read_text(encoding="utf-8"))["rows"],
    }
    policy = DualPolicy()
    cv_no_fb = CrossVerifyPolicy(
        anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
        normal_damping=0.55, passive_guard=True, semantic_person_fallback=False,
    )
    sp = SubmersionPolicy()

    arms: dict[str, dict] = {}
    per_event: dict[str, list[dict]] = {}
    for name, ms in caches.items():
        ms_conf = enrich_evidence_with_confinement(ms)
        arms[f"{name}_raw_off"] = _eval_arm(ms, s_rows, labels, policy, decouple=False)
        arms[f"{name}_raw_on"] = _eval_arm(ms, s_rows, labels, policy, decouple=True)
        arms[f"{name}_full_off"] = _eval_arm(
            ms_conf, s_rows, labels, policy, decouple=False, cv=cv_no_fb, conf_on=True, sp=sp, w_adapt=True
        )
        arms[f"{name}_full_on"] = _eval_arm(
            ms_conf, s_rows, labels, policy, decouple=True, cv=cv_no_fb, conf_on=True, sp=sp, w_adapt=True
        )
        per_event[f"{name}_raw"] = _per_event_decouple(manifest_rows, ms, s_rows, policy)
        per_event[f"{name}_full"] = _per_event_decouple(manifest_rows, ms_conf, s_rows, policy, cv=cv_no_fb, conf_on=True, w_adapt=True)

    report = {
        "schema_version": "dual_v10_decouple_23seg_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "thresholds_tuned_on_regression": False,
        "arms": arms,
        "per_event_delta": per_event,
    }
    out_p = V10_DIR / "decouple_23seg_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("=== 23-SEG DECOUPLE FAST REVIEW CHECK (fixed DualPolicy, NO tuning) ===")
    for k, r in arms.items():
        g = r["graded"]
        print(
            f"  {k:26s} | Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) "
            f"| R {g['red']['hits']}/9 {r['red_matched']} FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m) "
            f"| dec_f={r['decoupled_frames']:3d} red_rsn={r['red_by_reason']}"
        )
    print(f"\nSaved: {out_p}")


if __name__ == "__main__":
    main()
