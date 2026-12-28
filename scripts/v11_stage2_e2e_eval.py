"""V11 Stage 2: live E7 end-to-end evaluation with C6 weights (B1 physics TCN +
#2 exact-L2 semantic + V10 normality + logit-damping p=1.0).

Motion branch re-extracted per fold with batch2_oof_folds TCNs (physics aug) and
V10 oof_folds normality; semantic branch reuses frozen V10 caches (embeddings
unchanged; #2 head is scale-corrected at load time only where used for logits).
Leakage guards vs fold_meta.json; resumable caches with model_tag=b1_phys_v11.

Time gate: extract ud_04 first; if it takes > --max-first-video-sec, or local
wall clock passes --deadline-hhmm before all 13 caches exist, exit code 42
(graceful fallback to C3 in Stage 3).

Writes ONLY outputs/experiments/dual_v11/e2e_stage2/.
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.evaluation.graded import measure
from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, decide, fuse
from drone_rescue.inference.joint import JointScorer
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from scripts.v10_eval_r6_r8_long_videos import build_video_specs, WISEFT_DET, NEW_REVIEW_DET
from scripts.v10_eval_synergy_and_submersion_fix import _split_submersion
from scripts.v10_train_and_ablate import infer_water_condition_v10
from scripts.v11_batch1_eval import V11, OOF_FOLDS, CACHE_DIR
from scripts.v11_batch2_train_and_ablate import KW_V10, KW_A020
from scripts.v11_operating_point_eval import derive_op, _policy_and_floors, POOL_STEMS
from scripts.v4_oof_calibration_and_ablation import _sigmoid, compact_branch, recalibrate_evidence
from scripts.v4_train_and_eval_cross_verify import SUP, POSE_ONNX, VESSEL_DET
from scripts.v9_train_and_ablate import fit_continuous_platt, water_adaptive_tcn_weight

S2_DIR = V11 / "e2e_stage2"
S2_CACHES = S2_DIR / "caches"
B2_FOLDS = V11 / "batch2_oof_folds"
B25_FOLDS = V11 / "batch25_oof_folds"
MODEL_TAG = "b1_phys_v11"
_sig = np.vectorize(_sigmoid)


def extract_motion_caches(specs, device, max_first_sec, deadline_hhmm):
    """Per-fold motion extraction with C6 weights; resumable; time-gated."""
    def _past_deadline():
        hh, mm = (int(v) for v in deadline_hhmm.split(":"))
        now = datetime.now()
        return (now.hour, now.minute) >= (hh, mm) and now.hour < 12

    by_fold = {}
    for sp in specs:
        by_fold.setdefault(sp["fold"], []).append(sp)
    # ud_04 (fold 2) first, then remaining folds ascending
    order = [2] + [k for k in sorted(by_fold) if k != 2]

    first_done = any(
        (S2_CACHES / f"{sp['stem']}_motion.json").is_file() for sp in specs if sp["stem"] == "ud_04"
    )
    for k in order:
        fold_specs = by_fold[k]
        fold_dir = OOF_FOLDS / f"fold_{k}"
        fold_meta = json.loads((fold_dir / "fold_meta.json").read_text(encoding="utf-8"))
        val_groups, train_groups = set(fold_meta["val_groups"]), set(fold_meta["train_groups"])
        pending = []
        for sp in fold_specs:
            grp = sp["source_group"]
            assert grp in val_groups and grp not in train_groups, f"Leakage guard failed: {grp} fold_{k}"
            cp = S2_CACHES / f"{sp['stem']}_motion.json"
            if cp.is_file():
                data = json.loads(cp.read_text(encoding="utf-8"))
                if (data.get("model_tag") == MODEL_TAG and data.get("video_sha256") == sp["video_sha256"]
                        and data.get("start_frame") == sp["start_frame"] and data.get("end_frame") == sp["end_frame"]
                        and data.get("fold") == k):
                    print(f"  [cache hit] {cp.name} ({len(data['evidence'])} obs)", flush=True)
                    continue
            pending.append(sp)
        if not pending:
            continue
        if _past_deadline():
            print(f"[S2] deadline {deadline_hhmm} passed with {sum(len(v) for v in by_fold.values()) - len(pending)}+ cached; abort -> 42", flush=True)
            sys.exit(42)
        print(f"[S2 extract fold_{k}] {[p['stem'] for p in pending]}", flush=True)
        model = JointScorer(
            detector_weights=WISEFT_DET,
            temporal_weights=B2_FOLDS / f"fold_{k}" / "motion_tcn_surface.pth",
            aerial_weights=B2_FOLDS / f"fold_{k}" / "motion_tcn_aerial.pth",
            normality_weights=fold_dir / "normality.pth",
            review_weights=NEW_REVIEW_DET,
            pose_weights=POSE_ONNX,
            vessel_weights=VESSEL_DET,
            confidence=0.18, tracking_confidence=0.06, cooperative=True,
            imgsz=640, tiled=True, tile_grid=2, review_scale=3, temporal_weight=0.85,
            device=device,
        )
        model.context_only = True
        try:
            for sp in pending:
                t0 = time.monotonic()
                res = model.score_video(Path(sp["video"]), start_frame=sp["start_frame"], end_frame=sp["end_frame"],
                                        sample_hz=10, max_age=14, batch_size=4, include_boxes=True)
                dt = time.monotonic() - t0
                payload = {"stem": sp["stem"], "branch": "motion", "fold": k, "model_tag": MODEL_TAG,
                           "source_group": sp["source_group"], "video_sha256": sp["video_sha256"],
                           "start_frame": sp["start_frame"], "end_frame": sp["end_frame"],
                           "fps": res["fps"], "frame_count": res["frame_count"],
                           "extract_seconds": round(dt, 2), "evidence": res["evidence"]}
                (S2_CACHES / f"{sp['stem']}_motion.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
                print(f"  [done fold_{k}] {sp['stem']} ({sp['duration_s']:.1f}s) -> {len(res['evidence'])} obs "
                      f"in {dt:.1f}s ({dt / max(sp['duration_s'], 1e-3):.2f}x)", flush=True)
                if sp["stem"] == "ud_04" and not first_done:
                    first_done = True
                    if dt > max_first_sec:
                        print(f"[S2] time gate: ud_04 took {dt:.1f}s > {max_first_sec}s; abort -> 42", flush=True)
                        sys.exit(42)
        finally:
            del model
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-first-video-sec", type=float, default=720.0)
    parser.add_argument("--deadline-hhmm", default="07:30")
    args = parser.parse_args()
    t0 = time.monotonic()
    S2_CACHES.mkdir(parents=True, exist_ok=True)
    specs = build_video_specs()

    extract_motion_caches(specs, args.device, args.max_first_video_sec, args.deadline_hhmm)
    print("[S2] all 13 motion caches ready", flush=True)

    # --- leak-free per-fold Platt on C6 logits (B1 tcn + L2 sem), CPU ---
    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r8_balanced_splits.json").read_text(encoding="utf-8"))
    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long().numpy()
    x_sem_all = sem_data["X"].float()
    groups_all = [str(g) for g in tcn_data["groups"]]
    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    folds_all = np.array([int(splits["fold_of_group"][g]) for g in groups_all], dtype=np.int64)
    n = len(y_all)
    d_tcn = np.zeros(n, dtype=np.float32)
    d_sem = np.zeros(n, dtype=np.float32)
    cpu = torch.device("cpu")
    for k in range(5):
        va = np.where(folds_all == k)[0]
        t_mod, _ = load_tcn_checkpoint(B2_FOLDS / f"fold_{k}" / "motion_tcn_surface.pth", device=cpu)
        s_mod, _ = load_tcn_checkpoint(B25_FOLDS / f"fold_{k}" / "semantic.pth", device=cpu)
        assert float(s_mod.target_norm.item()) > 0.0, f"fold {k}: semantic head not L2-normalized"
        with torch.no_grad():
            wl, _ = t_mod(x_all[va], m_all[va])
            d_tcn[va] = (wl[:, 1] - wl[:, 0]).numpy()
            sl, _ = s_mod(x_sem_all[va].unsqueeze(1))
            d_sem[va] = (sl[:, 1] - sl[:, 0]).numpy()
    y_sel = y_all[sel_idx]
    f_sel = folds_all[sel_idx]
    dt_sel, ds_sel = d_tcn[sel_idx], d_sem[sel_idx]
    w_tcn_sel = water_adaptive_tcn_weight(x_all.numpy())[sel_idx]

    preds_reg, nested_reg = {}, {}
    for name, kw in (("v10_balanced_a075", KW_V10), ("prior_corr_a020", KW_A020)):
        pt = np.zeros_like(dt_sel)
        ps = np.zeros_like(ds_sel)
        plist = []
        for k in range(5):
            tr, va = f_sel != k, f_sel == k
            at, bt = fit_continuous_platt(dt_sel[tr], y_sel[tr], **kw)
            as_, bs = fit_continuous_platt(ds_sel[tr], y_sel[tr], **kw)
            plist.append([at, bt, as_, bs])
            pt[va] = _sig(at * dt_sel[va] + bt).astype(np.float32)
            ps[va] = _sig(as_ * ds_sel[va] + bs).astype(np.float32)
        pj = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(pt, ps, w_tcn_sel)], dtype=np.float32)
        preds_reg[name] = {"tcn": pt, "sem": ps, "joint": pj}
        nested_reg[name] = plist
    raw_sel = {"tcn": _sig(dt_sel).astype(np.float32), "sem": _sig(ds_sel).astype(np.float32)}
    raw_sel["joint"] = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(raw_sel["tcn"], raw_sel["sem"], w_tcn_sel)], dtype=np.float32)
    methods = [("platt_map", 1.0), ("oof_tpr_match", 1.0), ("oof_fpr_match", 1.0),
               ("oof_fpr_match", 0.75), ("oof_fpr_match", 0.50)]
    ops_nested = {}
    for reg in preds_reg:
        for meth, scale in methods:
            per_fold = []
            for k in range(5):
                tr = f_sel != k
                at, bt, as_, bs = nested_reg[reg][k]
                raw_tr = {b: arr[tr] for b, arr in raw_sel.items()}
                cal_tr = {b: arr[tr] for b, arr in preds_reg[reg].items()}
                per_fold.append(derive_op(meth, raw_tr, cal_tr, y_sel[tr], at=at, bt=bt, as_=as_, bs=bs, scale=scale))
            ops_nested[(reg, meth, scale)] = per_fold
    print("[S2] leak-free per-fold Platt + ops derived", flush=True)

    # --- replay arms ---
    m_new = {s["stem"]: json.loads((S2_CACHES / f"{s['stem']}_motion.json").read_text(encoding="utf-8")) for s in specs}
    m_v10 = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_motion.json").read_text(encoding="utf-8")) for s in specs}
    s_raw = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_semantic.json").read_text(encoding="utf-8")) for s in specs}
    cam_data = json.loads((V11 / "r6_r8_camera_shifts.json").read_text(encoding="utf-8"))
    cam_by_sha = {sha: {int(kk): tuple(vv) for kk, vv in d.items()} for sha, d in cam_data["shifts"].items()}
    m_new_conf = {kk: enrich_evidence_with_confinement([v])[0] for kk, v in m_new.items()}
    m_v10_conf = {kk: enrich_evidence_with_confinement([v])[0] for kk, v in m_v10.items()}
    sp_policy = SubmersionPolicy()
    cv_mult = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                                normal_damping=0.55, passive_guard=True, semantic_person_fallback=False)
    cv_logit = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                                 normal_damping=0.55, passive_guard=True, semantic_person_fallback=False,
                                 damping_mode="logit", normal_logit_penalty=1.0, borderline_logit_penalty=0.35)

    def _run_arm(motion_src, reg=None, op_key=None, *, cam_subm=True, pool_hybrid=False, cv=None):
        cv = cv or cv_mult
        rows_std, per_video = [], {}
        subm_neg_y = subm_neg_r = 0
        comb_tot = comb_y = comb_r = t1_r = 0
        y_lats, r_lats = [], []
        for sp in specs:
            stem, k = sp["stem"], sp["fold"]
            use_reg = reg
            if pool_hybrid:
                use_reg = "v10_balanced_a075" if stem in POOL_STEMS else "prior_corr_a020"
            if use_reg:
                at, bt, as_, bs = nested_reg[use_reg][k]
                md0 = recalibrate_evidence([motion_src[stem]], t_old=1.0, a_new=at, b_new=bt, is_motion=True)[0]
                sd0 = recalibrate_evidence([s_raw[stem]], t_old=1.0, a_new=as_, b_new=bs, is_motion=False)[0]
                md = enrich_evidence_with_confinement([md0])[0]
            else:
                md = m_new_conf[stem] if motion_src is m_new else m_v10_conf[stem]
                sd0 = s_raw[stem]
            if op_key:
                meth, scale = op_key
                pol, floors = _policy_and_floors(ops_nested[(use_reg, meth, scale)][k])
            else:
                pol, floors = DualPolicy(), {}
            cam_map = cam_by_sha.get(sp["video_sha256"], {}) if cam_subm else None
            res = decide(associate(md["evidence"], sd0["evidence"]), float(md["fps"]), int(md["frame_count"]), pol,
                         vessel_context=True, cross_verify=cv, confinement_aware=True,
                         submersion=sp_policy, water_adaptive=True,
                         decouple_fast_review=True, passive_dual_confirm=True,
                         camera_shifts=cam_map, **floors)
            fps, fc = float(md["fps"]), int(md["frame_count"])
            clean_graded, subm_events = _split_submersion(res)
            row = {"video_sha256": sp["video_sha256"], "start_frame": sp["start_frame"], "end_frame": sp["end_frame"],
                   "fps": fps, "frame_count": fc, "events": sp["events"], "event_targets": sp["event_targets"],
                   "group": sp["source_group"], "tier": sp["tier"], "is_pure_negative": sp["is_pure_negative"],
                   "graded": clean_graded}
            rows_std.append(row)
            v_my, v_mr = measure([row], "yellow"), measure([row], "red")
            v_sy = sum(1 for e in subm_events if e["level"] == "yellow")
            v_sr = sum(1 for e in subm_events if e["level"] == "red")
            if sp["is_pure_negative"]:
                subm_neg_y += v_sy
                subm_neg_r += v_sr
            per_video[stem] = {"yellow_hits": v_my["hits"], "red_hits": v_mr["hits"],
                               "yellow_fa": v_my["false_alerts"], "red_fa": v_mr["false_alerts"],
                               "submersion_yellow_alerts": v_sy, "submersion_red_alerts": v_sr}
            for ei, em in enumerate(sp["event_meta"]):
                sf, ef = em["start_frame"], em["end_frame"]
                lcx, lcy = em["last_centroid"]
                win_end = min(fc, ef + int(round(35.0 * fps)))
                hy, hr = ei in v_my["matched_indices"], ei in v_mr["matched_indices"]
                hy_lat = round(float(v_my["matched_indices"][ei]), 2) if hy else None
                hr_lat = round(float(v_mr["matched_indices"][ei]), 2) if hr else None
                for se in subm_events:
                    if not (sf <= se["frame"] <= win_end):
                        continue
                    pp = se.get("projected_point")
                    if pp and math.hypot(float(pp[0]) - lcx, float(pp[1]) - lcy) <= 0.15:
                        if se["level"] == "yellow" and not hy:
                            hy = True
                            hy_lat = hy_lat if hy_lat is not None else round((se["frame"] - sf) / fps, 2)
                        if se["level"] == "red" and not hr:
                            hr = True
                            hr_lat = hr_lat if hr_lat is not None else round((se["frame"] - sf) / fps, 2)
                comb_tot += 1
                comb_y += int(hy)
                comb_r += int(hr)
                if hy and hy_lat is not None:
                    y_lats.append(hy_lat)
                if hr and hr_lat is not None:
                    r_lats.append(hr_lat)
                if sp["tier"] == "double_unseen":
                    t1_r += int(hr)
        t1_rows = [r for r in rows_std if r["tier"] == "double_unseen"]
        neg_rows = [r for r in rows_std if r["is_pure_negative"]]
        return {
            "overall_strict_iou": compact_branch({"yellow": measure(rows_std, "yellow"), "red": measure(rows_std, "red")}),
            "tier1_strict_iou": compact_branch({"yellow": measure(t1_rows, "yellow"), "red": measure(t1_rows, "red")}),
            "pure_negative": {"yellow_fa": measure(neg_rows, "yellow")["false_alerts"],
                              "red_fa": measure(neg_rows, "red")["false_alerts"],
                              "submersion_yellow_fa": subm_neg_y, "submersion_red_fa": subm_neg_r},
            "combined": {"events": comb_tot, "yellow_hits": comb_y, "red_hits": comb_r, "tier1_red_hits": t1_r,
                         "median_yellow_latency_s": round(float(statistics.median(y_lats)), 2) if y_lats else None,
                         "median_red_latency_s": round(float(statistics.median(r_lats)), 2) if r_lats else None},
            "per_video": per_video,
        }

    arms = {"V10_raw_mult_baseline": _run_arm(m_v10, cam_subm=False, cv=cv_mult)}
    ov = arms["V10_raw_mult_baseline"]["overall_strict_iou"]
    assert (ov["yellow"]["hits"], ov["yellow"]["false_alerts"], ov["red"]["hits"], ov["red"]["false_alerts"]) == (11, 572, 8, 43), f"E7 parity failed: {ov}"
    print("[S2] V10 baseline parity OK", flush=True)

    arms["S2_raw_mult"] = _run_arm(m_new, cv=cv_mult)
    arms["S2_raw_logit_p10"] = _run_arm(m_new, cv=cv_logit)
    for tag, cv in (("mult", cv_mult), ("logit_p10", cv_logit)):
        arms[f"S2_hyb_old_thr_{tag}"] = _run_arm(m_new, None, None, pool_hybrid=True, cv=cv)
        arms[f"S2_hyb_platt_map_{tag}"] = _run_arm(m_new, None, ("platt_map", 1.0), pool_hybrid=True, cv=cv)
        arms[f"S2_hyb_tpr_{tag}"] = _run_arm(m_new, None, ("oof_tpr_match", 1.0), pool_hybrid=True, cv=cv)
    for scale, tag in ((1.0, "fpr100"), (0.75, "fpr075"), (0.50, "fpr050")):
        arms[f"S2_hyb_{tag}_logit_p10"] = _run_arm(m_new, None, ("oof_fpr_match", scale), pool_hybrid=True, cv=cv_logit)

    for name, a in arms.items():
        c, o = a["combined"], a["overall_strict_iou"]
        print(f"[S2] {name:28s} Y={o['yellow']['hits']} YFA={o['yellow']['false_alerts']} "
              f"R={o['red']['hits']} RFA={o['red']['false_alerts']} T1R={c['tier1_red_hits']} "
              f"combR={c['red_hits']} submRFA={a['pure_negative']['submersion_red_fa']}", flush=True)

    report = {
        "schema_version": "dual_v11_stage2_e2e_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.monotonic() - t0, 2),
        "model_tag": MODEL_TAG,
        "weights": {"tcn_surface_aerial": "batch2_oof_folds/fold_k (B1 physics aug)",
                    "normality": "dual_v10/oof_folds/fold_k (V10)",
                    "semantic_cache": "dual_v10/r6_r8_e2e/caches (frozen V10)",
                    "cv_policy": "logit p=1.0 b=0.35 (C6)"},
        "extract_seconds": {s["stem"]: m_new[s["stem"]]["extract_seconds"] for s in specs},
        "nested_platt_params": nested_reg,
        "arms": arms,
    }
    out_p = S2_DIR / "e2e_stage2_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[S2] Completed in {report['runtime_seconds']}s. Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()