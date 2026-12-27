"""End-to-end real long-video evaluation on R6-R8 (13 videos, ~835s = 13.9 min).

Uses strictly out-of-fold V10 temporal checkpoints (outputs/experiments/dual_v10/oof_folds/fold_{k}/)
paired with:
  - Motion detector: outputs/experiments/dual_v9/yolo_upgrade/best_wiseft.pt
  - Reviewer:        outputs/experiments/dual_v10/yolo11s_review_ft/best_review.pt
  - Semantic det:    SEM_DET (YOLOv8m from v4_train_and_eval_cross_verify)

Identical inference settings:
  sample_hz=10, tiled=True, tile_grid=2, imgsz=640, review_scale=3,
  temporal_weight=0.85, context_only=True, confidence=0.18, tracking_confidence=0.06.

Zero threshold tuning; fixed DualPolicy().
Writes caches to outputs/experiments/dual_v10/r6_r8_e2e/caches/ and report to
outputs/experiments/dual_v10/r6_r8_e2e/e2e_report.json.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import time

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.evaluation.graded import measure
from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, decide
from drone_rescue.inference.joint import JointScorer
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from scripts.v4_oof_calibration_and_ablation import compact_branch
from scripts.v4_train_and_eval_cross_verify import POSE_ONNX, SEM_DET, VESSEL_DET

SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
V9_DIR = ROOT / "outputs/experiments/dual_v9"
V10_DIR = ROOT / "outputs/experiments/dual_v10"
OOF_ROOT = V10_DIR / "oof_folds"
OUT_DIR = V10_DIR / "r6_r8_e2e"
CACHE_DIR = OUT_DIR / "caches"

WISEFT_DET = V9_DIR / "yolo_upgrade/best_wiseft.pt"
NEW_REVIEW_DET = V10_DIR / "yolo11s_review_ft/best_review.pt"

# (stem, round, start_s, end_s_or_None, fold_k, tier, note)
ROSTER: list[tuple[str, str, float, float | None, int, str, str]] = [
    # Tier 1: double_unseen (unseen by YOLO26m best_wiseft, YOLO11s best_review, AND fold-OOF TCN/Sem/Norm)
    ("ud_04", "R6", 0.0, 65.0, 2, "double_unseen", "ocean face-down passive drowning"),
    ("ud_09", "R6", 0.0, None, 1, "double_unseen", "murky river drowning + rescuer"),
    ("ud_12", "R6", 0.0, None, 3, "double_unseen", "reservoir 2-phase drowning"),
    ("ub7_07", "R7", 0.0, None, 3, "double_unseen", "murky river wild-swim pure negative"),
    ("ub7_08", "R7", 85.0, 165.0, 1, "double_unseen", "villa pool 2-girl drowning + submersion"),
    # Tier 2: yolo_wiseft_unseen_oof (R8) or oof_temporal_only (R6/R7 non-holdouts)
    ("ub7_02", "R7", 30.0, 195.0, 0, "oof_temporal_only", "fish-pond drowning + 34s prolonged submersion"),
    ("ud_01", "R6", 0.0, None, 4, "oof_temporal_only", "indoor pool child drowning + 37s submersion"),
    ("ud_02", "R6", 35.0, 155.0, 1, "oof_temporal_only", "murky pond 3-child drowning + 2 rescuers"),
    ("ub7_01", "R7", 0.0, 70.0, 1, "oof_temporal_only", "6 wild-swimming styles pure negative"),
    ("ub8_01", "R8", 0.0, None, 3, "yolo_wiseft_unseen_oof", "outdoor murky open-water swim pure negative"),
    ("ub8_02", "R8", 0.0, None, 4, "yolo_wiseft_unseen_oof", "8 civilian swim strokes pure negative"),
    ("ub8_05", "R8", 0.0, None, 0, "yolo_wiseft_unseen_oof", "outdoor cold-water swim pure negative"),
    ("ub8_06", "R8", 0.0, None, 3, "yolo_wiseft_unseen_oof", "5m sea-cliff diving pure negative"),
]

ROUND_SOURCES = {
    "R6": (
        ROOT / "outputs/experiments/dual_v3/acquisition/user_drowning_20261224/manifest.json",
        SUP / "round6_user/keyframes_r6.json",
        "user_drowning",
    ),
    "R7": (
        ROOT / "outputs/experiments/dual_v3/acquisition/user_batch_20261225/manifest.json",
        SUP / "round7_user/keyframes_r7.json",
        "user_batch_r7",
    ),
    "R8": (
        ROOT / "outputs/experiments/dual_v3/acquisition/user_normal_20261225/manifest.json",
        SUP / "round8_user/keyframes_r8.json",
        "user_normal_r8",
    ),
}


def build_video_specs() -> list[dict]:
    manifests: dict[str, dict[str, dict]] = {}
    keyframes: dict[str, dict] = {}
    for rname, (mp, kp, _) in ROUND_SOURCES.items():
        manifests[rname] = {m["stem"]: m for m in json.loads(mp.read_text(encoding="utf-8"))}
        keyframes[rname] = json.loads(kp.read_text(encoding="utf-8"))

    specs = []
    for stem, rname, start_s, end_s, fold_k, tier, note in ROSTER:
        m = manifests[rname][stem]
        vpath = Path(m["path"])
        if not vpath.is_file():
            raise FileNotFoundError(f"Missing video: {vpath}")
        cap = cv2.VideoCapture(str(vpath))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if not (fps > 0 and total_fc > 0):
            raise ValueError(f"Bad video metadata for {stem}: fps={fps}, frames={total_fc}")

        start_f = max(0, min(total_fc - 1, int(round(start_s * fps))))
        end_f = total_fc if end_s is None else max(start_f + 1, min(total_fc, int(round(end_s * fps))))
        clip_fc = end_f - start_f
        t0_s = start_f / fps

        # Build clip-relative distress ground truth
        trs = keyframes[rname]["videos"].get(stem, {}).get("tracks", [])
        events: list[list[int]] = []
        event_targets: list[list[list]] = []
        event_meta: list[dict] = []
        for tr in trs:
            if tr.get("role") != "distress_pos":
                continue
            by_f: dict[int, list[float]] = {}
            for kf in tr.get("keyframes", []):
                t_rel = float(kf["t"]) - t0_s
                f_rel = int(round(t_rel * fps))
                if 0 <= f_rel < clip_fc:
                    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in kf["box"])
                    if x2 > x1 and y2 > y1:
                        by_f[f_rel] = [x1, y1, x2, y2]
            if not by_f:
                continue
            ordered = sorted(by_f.items(), key=lambda kv: kv[0])
            first_f = ordered[0][0]
            last_f = ordered[-1][0]
            ev_end = min(clip_fc, last_f + 1)
            if ev_end <= first_f:
                continue
            last_box = ordered[-1][1]
            events.append([first_f, ev_end])
            event_targets.append([[f, b] for f, b in ordered])
            event_meta.append({
                "track_id": tr.get("id"),
                "start_frame": first_f,
                "end_frame": ev_end,
                "start_s": round(first_f / fps, 2),
                "end_s": round(ev_end / fps, 2),
                "last_centroid": [
                    round(0.5 * (last_box[0] + last_box[2]), 4),
                    round(0.5 * (last_box[1] + last_box[3]), 4),
                ],
            })

        group = m.get("source_group", f"{ROUND_SOURCES[rname][2]}:{stem}")
        specs.append({
            "stem": stem,
            "round": rname,
            "video": str(vpath),
            "video_sha256": m["sha256"],
            "source_group": group,
            "fold": fold_k,
            "tier": tier,
            "note": note,
            "fps": fps,
            "start_frame": start_f,
            "end_frame": end_f,
            "frame_count": clip_fc,
            "duration_s": round(clip_fc / fps, 2),
            "is_pure_negative": len(events) == 0,
            "events": events,
            "event_targets": event_targets,
            "event_meta": event_meta,
        })
    return specs


def _extract_fold_branch(fold_k: int, branch: str, fold_specs: list[dict], device: str) -> dict[str, dict]:
    fold_dir = OOF_ROOT / f"fold_{fold_k}"
    fold_meta = json.loads((fold_dir / "fold_meta.json").read_text(encoding="utf-8"))
    val_groups = set(fold_meta["val_groups"])
    train_groups = set(fold_meta["train_groups"])
    for sp in fold_specs:
        grp = sp["source_group"]
        assert grp in val_groups, f"Leakage guard failed: {grp} not in fold_{fold_k} val_groups!"
        assert grp not in train_groups, f"Leakage guard failed: {grp} IS in fold_{fold_k} train_groups!"

    pending = []
    loaded: dict[str, dict] = {}
    for sp in fold_specs:
        cp = CACHE_DIR / f"{sp['stem']}_{branch}.json"
        if cp.is_file():
            data = json.loads(cp.read_text(encoding="utf-8"))
            if (
                data.get("video_sha256") == sp["video_sha256"]
                and data.get("start_frame") == sp["start_frame"]
                and data.get("end_frame") == sp["end_frame"]
                and data.get("fold") == fold_k
            ):
                loaded[sp["stem"]] = data
                print(f"  [cache hit] {cp.name} ({len(data['evidence'])} obs)", flush=True)
                continue
        pending.append(sp)

    if not pending:
        return loaded

    if branch == "motion":
        scorer_kwargs = dict(
            detector_weights=WISEFT_DET,
            temporal_weights=fold_dir / "motion_tcn_surface.pth",
            aerial_weights=fold_dir / "motion_tcn_aerial.pth",
            normality_weights=fold_dir / "normality.pth",
            review_weights=NEW_REVIEW_DET,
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
        )
    elif branch == "semantic":
        scorer_kwargs = dict(
            detector_weights=SEM_DET,
            temporal_weights=fold_dir / "semantic.pth",
            confidence=0.18,
            tracking_confidence=0.06,
            cooperative=True,
            imgsz=640,
            tiled=True,
            tile_grid=2,
        )
    else:
        raise ValueError(f"Unknown branch: {branch}")

    print(f"[extract fold_{fold_k} {branch}] loading model for {[p['stem'] for p in pending]}", flush=True)
    model = JointScorer(**scorer_kwargs, device=device)
    model.context_only = True
    try:
        for sp in pending:
            t0 = time.monotonic()
            res = model.score_video(
                Path(sp["video"]),
                start_frame=sp["start_frame"],
                end_frame=sp["end_frame"],
                sample_hz=10,
                max_age=14,
                batch_size=4,
                include_boxes=True,
            )
            dt = time.monotonic() - t0
            payload = {
                "stem": sp["stem"],
                "branch": branch,
                "fold": fold_k,
                "source_group": sp["source_group"],
                "video_sha256": sp["video_sha256"],
                "start_frame": sp["start_frame"],
                "end_frame": sp["end_frame"],
                "fps": res["fps"],
                "frame_count": res["frame_count"],
                "extract_seconds": round(dt, 2),
                "evidence": res["evidence"],
            }
            cp = CACHE_DIR / f"{sp['stem']}_{branch}.json"
            cp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
            loaded[sp["stem"]] = payload
            print(
                f"  [done fold_{fold_k} {branch}] {sp['stem']} ({sp['duration_s']:.1f}s) "
                f"-> {len(res['evidence'])} obs in {dt:.1f}s ({dt/max(sp['duration_s'],1e-3):.2f}x)",
                flush=True,
            )
    finally:
        del model
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return loaded


def _split_submersion(res: dict) -> tuple[dict, list[dict]]:
    subm_reasons = {"submersion_watch", "prolonged_submersion"}
    normal_events = [e for e in res["events"] if e.get("reason") not in subm_reasons]
    subm_events = [e for e in res["events"] if e.get("reason") in subm_reasons]
    return {"events": normal_events, "observations": res["observations"]}, subm_events


def _median_or_none(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 2) if vals else None


def _eval_arm(
    specs: list[dict],
    m_by_stem: dict[str, dict],
    m_conf_by_stem: dict[str, dict],
    s_by_stem: dict[str, dict],
    policy: DualPolicy,
    *,
    mode: str = "joint",
    decouple: bool = False,
    cv: CrossVerifyPolicy | None = None,
    conf_on: bool = False,
    sp: SubmersionPolicy | None = None,
    w_adapt: bool = False,
) -> dict:
    rows_std = []
    per_video = {}
    tot_dec_frames = 0
    tot_dec_red = 0
    tot_prog_sup = 0
    subm_agg: Counter[str] = Counter()
    subm_neg_y = 0
    subm_neg_r = 0

    comb_total_events = 0
    comb_y_hits = 0
    comb_r_hits = 0
    comb_y_by_subm = 0
    comb_r_by_subm = 0
    t1_comb_total = 0
    t1_comb_y = 0
    t1_comb_r = 0

    y_latencies: list[float] = []
    r_latencies: list[float] = []
    y_reason_cnt: Counter[str] = Counter()
    r_reason_cnt: Counter[str] = Counter()

    for spec in specs:
        stem = spec["stem"]
        md = m_conf_by_stem[stem] if conf_on else m_by_stem[stem]
        sd = s_by_stem[stem]
        fps = float(md["fps"])
        fc = int(md["frame_count"])
        assert fc == spec["frame_count"], f"Frame count mismatch {stem}: {fc} != {spec['frame_count']}"

        if conf_on:
            tot_prog_sup += sum(1 for o in md["evidence"] if o.get("is_progressing_swimmer"))

        if mode == "motion":
            res = decide(
                associate(md["evidence"], []), fps, fc, policy,
                vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
                submersion=sp, water_adaptive=w_adapt, decouple_fast_review=decouple,
            )
        elif mode == "semantic":
            res = decide(
                associate([], sd["evidence"]), fps, fc, policy,
                semantic_internal=True, vessel_context=True,
            )
        else:
            res = decide(
                associate(md["evidence"], sd["evidence"]), fps, fc, policy,
                vessel_context=True, cross_verify=cv, confinement_aware=conf_on,
                submersion=sp, water_adaptive=w_adapt, decouple_fast_review=decouple,
            )

        dec_f = sum(1 for o in res["observations"] if o.get("fast_review_decoupled")) if decouple else 0
        tot_dec_frames += dec_f
        for ev in res["events"]:
            if ev["level"] == "yellow":
                y_reason_cnt[ev.get("reason", "?")] += 1
            elif ev["level"] == "red":
                r_reason_cnt[ev.get("reason", "?")] += 1
                if ev.get("reason") == "agreement":
                    # Check if this frame had fast_review_decoupled on same track
                    if any(
                        o["frame"] == ev["frame"] and o["track"] == ev["track"] and o.get("fast_review_decoupled")
                        for o in res["observations"]
                    ):
                        tot_dec_red += 1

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

        # Combined real-world event matching (IoU>=0.30 OR nearby SubmersionWatchdog)
        v_comb_y = 0
        v_comb_r = 0
        v_ev_details = []
        y_matched = v_my["matched_indices"]
        r_matched = v_mr["matched_indices"]
        for ei, em in enumerate(spec["event_meta"]):
            sf, ef = em["start_frame"], em["end_frame"]
            lcx, lcy = em["last_centroid"]
            win_end = min(fc, ef + int(round(35.0 * fps)))
            hy_iou = ei in y_matched
            hr_iou = ei in r_matched
            hy_lat = round(float(y_matched[ei]), 2) if hy_iou else None
            hr_lat = round(float(r_matched[ei]), 2) if hr_iou else None

            hy_subm = False
            hr_subm = False
            for se in subm_events:
                if not (sf <= se["frame"] <= win_end):
                    continue
                pp = se.get("projected_point")
                if not pp:
                    continue
                if math.hypot(float(pp[0]) - lcx, float(pp[1]) - lcy) <= 0.15:
                    if se["level"] == "yellow" and not hy_subm:
                        hy_subm = True
                        if hy_lat is None:
                            hy_lat = round((se["frame"] - sf) / fps, 2)
                    if se["level"] == "red" and not hr_subm:
                        hr_subm = True
                        if hr_lat is None:
                            hr_lat = round((se["frame"] - sf) / fps, 2)

            hit_y = hy_iou or hy_subm
            hit_r = hr_iou or hr_subm
            if hit_y:
                comb_y_hits += 1
                v_comb_y += 1
                if not hy_iou and hy_subm:
                    comb_y_by_subm += 1
                if hy_lat is not None:
                    y_latencies.append(hy_lat)
            if hit_r:
                comb_r_hits += 1
                v_comb_r += 1
                if not hr_iou and hr_subm:
                    comb_r_by_subm += 1
                if hr_lat is not None:
                    r_latencies.append(hr_lat)
            comb_total_events += 1
            if spec["tier"] == "double_unseen":
                t1_comb_total += 1
                t1_comb_y += int(hit_y)
                t1_comb_r += int(hit_r)
            v_ev_details.append({
                "track": em["track_id"],
                "span_s": [em["start_s"], em["end_s"]],
                "yellow_iou": hy_iou,
                "yellow_subm": hy_subm,
                "yellow_latency_s": hy_lat,
                "red_iou": hr_iou,
                "red_subm": hr_subm,
                "red_latency_s": hr_lat,
            })

        per_video[stem] = {
            "round": spec["round"],
            "tier": spec["tier"],
            "fold": spec["fold"],
            "duration_s": spec["duration_s"],
            "is_pure_negative": spec["is_pure_negative"],
            "events": len(spec["events"]),
            "yellow_iou_hits": v_my["hits"],
            "red_iou_hits": v_mr["hits"],
            "yellow_comb_hits": v_comb_y,
            "red_comb_hits": v_comb_r,
            "yellow_fa": v_my["false_alerts"],
            "yellow_fa_per_min": round(v_my["false_per_minute"], 3),
            "red_fa": v_mr["false_alerts"],
            "red_fa_per_min": round(v_mr["false_per_minute"], 3),
            "decoupled_frames": dec_f,
            "submersion_stats": s_stats,
            "submersion_yellow_alerts": v_subm_y,
            "submersion_red_alerts": v_subm_r,
            "submersion_events": subm_events,
            "event_details": v_ev_details,
        }

    t1_rows = [r for r in rows_std if r["tier"] == "double_unseen"]
    neg_rows = [r for r in rows_std if r["is_pure_negative"]]

    def _pack(rs):
        if not rs:
            return {}
        return compact_branch({"yellow": measure(rs, "yellow"), "red": measure(rs, "red")})

    neg_dur_min = sum(r["frame_count"] / r["fps"] for r in neg_rows) / 60.0
    return {
        "overall_strict_iou": _pack(rows_std),
        "tier1_double_unseen_strict_iou": _pack(t1_rows),
        "pure_negative_strict_iou": {
            "duration_min": round(neg_dur_min, 2),
            "yellow_fa": measure(neg_rows, "yellow")["false_alerts"],
            "yellow_fa_per_min": round(measure(neg_rows, "yellow")["false_per_minute"], 3),
            "red_fa": measure(neg_rows, "red")["false_alerts"],
            "red_fa_per_min": round(measure(neg_rows, "red")["false_per_minute"], 3),
            "submersion_yellow_fa": subm_neg_y,
            "submersion_red_fa": subm_neg_r,
        },
        "combined_real_world": {
            "events": comb_total_events,
            "yellow_hits": comb_y_hits,
            "yellow_recall": round(comb_y_hits / max(comb_total_events, 1), 4),
            "yellow_rescued_by_submersion": comb_y_by_subm,
            "red_hits": comb_r_hits,
            "red_recall": round(comb_r_hits / max(comb_total_events, 1), 4),
            "red_rescued_by_submersion": comb_r_by_subm,
            "median_yellow_latency_s": _median_or_none(y_latencies),
            "median_red_latency_s": _median_or_none(r_latencies),
            "tier1_events": t1_comb_total,
            "tier1_yellow_hits": t1_comb_y,
            "tier1_red_hits": t1_comb_r,
        },
        "diagnostics": {
            "decoupled_frames": tot_dec_frames,
            "decoupled_agreement_red_triggers": tot_dec_red,
            "confinement_progressing_obs": tot_prog_sup,
            "yellow_by_reason": dict(y_reason_cnt),
            "red_by_reason": dict(r_reason_cnt),
            "submersion_stats": dict(subm_agg),
        },
        "per_video": per_video,
    }


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    for p in (WISEFT_DET, NEW_REVIEW_DET):
        if not p.is_file():
            raise FileNotFoundError(f"Missing weight: {p}")

    specs = build_video_specs()
    tot_dur = sum(s["duration_s"] for s in specs)
    tot_ev = sum(len(s["events"]) for s in specs)
    neg_dur = sum(s["duration_s"] for s in specs if s["is_pure_negative"])
    print(f"=== R6-R8 E2E Benchmark: {len(specs)} videos, {tot_dur:.1f}s ({tot_dur/60:.2f}m), {tot_ev} distress events, {neg_dur:.1f}s pure-neg ===", flush=True)

    by_fold: dict[int, list[dict]] = defaultdict(list)
    for sp in specs:
        by_fold[sp["fold"]].append(sp)

    m_by_stem: dict[str, dict] = {}
    s_by_stem: dict[str, dict] = {}
    for fk in sorted(by_fold):
        f_specs = by_fold[fk]
        m_by_stem.update(_extract_fold_branch(fk, "motion", f_specs, device))
        s_by_stem.update(_extract_fold_branch(fk, "semantic", f_specs, device))

    # Pre-enrich confinement on motion evidence once
    m_conf_by_stem: dict[str, dict] = {}
    for stem, md in m_by_stem.items():
        enriched_list = enrich_evidence_with_confinement([md])
        m_conf_by_stem[stem] = enriched_list[0]

    policy = DualPolicy()
    cv_no_fb = CrossVerifyPolicy(
        anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
        normal_damping=0.55, passive_guard=True, semantic_person_fallback=False,
    )
    sp = SubmersionPolicy()

    arms = {
        "E0_baseline_coupled": _eval_arm(specs, m_by_stem, m_conf_by_stem, s_by_stem, policy, mode="joint", decouple=False),
        "E1_decouple_only": _eval_arm(specs, m_by_stem, m_conf_by_stem, s_by_stem, policy, mode="joint", decouple=True),
        "E2_decouple_cv_conf_wadapt": _eval_arm(
            specs, m_by_stem, m_conf_by_stem, s_by_stem, policy,
            mode="joint", decouple=True, cv=cv_no_fb, conf_on=True, sp=None, w_adapt=True,
        ),
        "E3_full_with_submersion": _eval_arm(
            specs, m_by_stem, m_conf_by_stem, s_by_stem, policy,
            mode="joint", decouple=True, cv=cv_no_fb, conf_on=True, sp=sp, w_adapt=True,
        ),
        "E4_motion_only": _eval_arm(specs, m_by_stem, m_conf_by_stem, s_by_stem, policy, mode="motion", decouple=False),
        "E5_semantic_only": _eval_arm(specs, m_by_stem, m_conf_by_stem, s_by_stem, policy, mode="semantic", decouple=False),
    }

    report = {
        "schema_version": "dual_v10_r6_r8_e2e_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "oof_strict": True,
        "thresholds_tuned": False,
        "detector_motion": str(WISEFT_DET),
        "reviewer_motion": str(NEW_REVIEW_DET),
        "detector_semantic": str(SEM_DET),
        "roster_summary": {
            "videos": len(specs),
            "total_duration_s": round(tot_dur, 2),
            "pure_negative_duration_s": round(neg_dur, 2),
            "total_distress_events": tot_ev,
            "tier1_double_unseen_events": sum(len(s["events"]) for s in specs if s["tier"] == "double_unseen"),
        },
        "videos": [
            {k: s[k] for k in ("stem", "round", "fold", "tier", "source_group", "start_frame", "end_frame", "duration_s", "is_pure_negative", "note", "event_meta")}
            for s in specs
        ],
        "arms": arms,
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    out_p = OUT_DIR / "e2e_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== R6-R8 E2E SUMMARY (fixed DualPolicy, strictly OOF temporal weights) ===")
    for name, r in arms.items():
        ov = r["overall_strict_iou"]
        cm = r["combined_real_world"]
        pn = r["pure_negative_strict_iou"]
        dg = r["diagnostics"]
        print(
            f"  {name:28s} | IoU Y {ov['yellow']['hits']}/{tot_ev} R {ov['red']['hits']}/{tot_ev} "
            f"| Comb Y {cm['yellow_hits']}/{tot_ev} (+{cm['yellow_rescued_by_submersion']}s) R {cm['red_hits']}/{tot_ev} (+{cm['red_rescued_by_submersion']}s) "
            f"| T1 R {cm['tier1_red_hits']}/{cm['tier1_events']} "
            f"| NegFA Y={pn['yellow_fa']}({pn['yellow_fa_per_min']:.2f}/m) R={pn['red_fa']}({pn['red_fa_per_min']:.2f}/m) submY/R={pn['submersion_yellow_fa']}/{pn['submersion_red_fa']} "
            f"| decF={dg['decoupled_frames']} decR={dg['decoupled_agreement_red_triggers']}"
        )
    print(f"\nSaved: {out_p} ({report['runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
