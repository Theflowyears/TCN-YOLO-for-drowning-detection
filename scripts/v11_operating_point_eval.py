"""V11 Phase B: Leak-free OOF operating-point re-derivation.

All thresholds derived ONLY from balanced-1208 OOF logits (per-fold f!=k for E7
videos in fold k; full fit for 23-seg maritime). Zero tuning on replay videos.
Writes outputs/experiments/dual_v11/operating_point_report.json only.
"""
from __future__ import annotations

from datetime import datetime, timezone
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
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from scripts.run_dual import score as score_dual_predictions
from scripts.v10_eval_r6_r8_long_videos import build_video_specs
from scripts.v10_eval_synergy_and_submersion_fix import _split_submersion
from scripts.v10_train_and_ablate import infer_water_condition_v10
from scripts.v11_batch1_eval import _boot_pair, V10, V11, OOF_FOLDS, CACHE_DIR
from scripts.v4_oof_calibration_and_ablation import _sigmoid, compact_branch, recalibrate_evidence
from scripts.v4_train_and_eval_cross_verify import SUP, binary_metrics
from scripts.tim_phase4_metrology_and_cascade import _calibration_metrics
from scripts.v9_train_and_ablate import fit_continuous_platt, water_adaptive_tcn_weight

REGIMES = {
    "v10_balanced_a075": dict(a_lo=0.75, a_hi=2.5, class_balanced=True, prior_correct=False),
    "prior_corr_a020": dict(a_lo=0.20, a_hi=2.5, class_balanced=True, prior_correct=True),
    "unweighted_a020": dict(a_lo=0.20, a_hi=2.5, class_balanced=False, prior_correct=False),
    "prior_corr_a075": dict(a_lo=0.75, a_hi=2.5, class_balanced=True, prior_correct=True),
}
POOL_STEMS = {"ud_01", "ub7_08"}
LEGACY = {"yellow": ("joint", 0.60), "solo": ("tcn", 0.85), "fast": ("joint", 0.80),
          "fast_branch_min": ("tcn", 0.75), "decouple_semantic_min": ("sem", 0.80),
          "passive_semantic_min": ("sem", 0.85)}
_sig = np.vectorize(_sigmoid)


def _logit(p):
    p = max(1e-6, min(1 - 1e-6, float(p)))
    return math.log(p / (1 - p))


def derive_op(method, raw, cal, y, *, at, bt, as_, bs, scale=1.0):
    """raw/cal: dict branch->p arrays (training OOF only). Returns threshold dict."""
    pos = y == 1
    neg = y == 0
    out = {}
    for key, (branch, thr_old) in LEGACY.items():
        pr, pc = raw[branch], cal[branch]
        if method == "platt_map":
            if branch == "tcn":
                v = _sigmoid(at * _logit(thr_old) + bt)
            elif branch == "sem":
                v = _sigmoid(as_ * _logit(thr_old) + bs)
            else:
                v = fuse(_sigmoid(at * _logit(thr_old) + bt), _sigmoid(as_ * _logit(thr_old) + bs), 0.70)
        elif method == "oof_tpr_match":
            tpr = float(np.mean(pr[pos] >= thr_old))
            v = float(np.quantile(pc[pos], np.clip(1 - tpr, 0.001, 0.999)))
        elif method == "oof_fpr_match":
            fpr = float(np.mean(pr[neg] >= thr_old))
            v = float(np.quantile(pc[neg], np.clip(1 - scale * fpr, 0.001, 0.999)))
        else:
            raise ValueError(method)
        out[key] = float(np.clip(v, 0.05, 0.98))
    out["yellow"] = min(out["yellow"], min(out["solo"], out["fast"]) - 0.01)
    return out


def _policy_and_floors(op):
    pol = DualPolicy(yellow=op["yellow"], solo=op["solo"], fast=op["fast"])
    floors = dict(fast_branch_min=op["fast_branch_min"],
                  decouple_semantic_min=op["decouple_semantic_min"],
                  passive_semantic_min=op["passive_semantic_min"])
    return pol, floors


def _eval_23seg_op(ms, ss, labels, policy, floors, *, cv, sp):
    rows = []
    subm_agg = {}
    for a, b in zip(ms, ss, strict=True):
        meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
        common = dict(vessel_context=True, cross_verify=cv, confinement_aware=True,
                      submersion=sp, water_adaptive=True,
                      decouple_fast_review=True, passive_dual_confirm=True, **floors)
        meta["motion_result"] = decide(associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy, **common)
        meta["semantic_result"] = decide(associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy,
                                         semantic_internal=True, vessel_context=True, **floors)
        g = decide(associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy, **common)
        for sk, sv in g.get("submersion_stats", {}).items():
            subm_agg[sk] = subm_agg.get(sk, 0) + int(sv)
        clean_g, _ = _split_submersion(g)
        meta["graded"] = clean_g
        rows.append(meta)
    sc = score_dual_predictions({"rows": rows}, labels)
    return {"graded": compact_branch(sc["graded"]),
            "yellow_matched": sorted(sc["graded"]["yellow"]["matched_indices"].keys()),
            "red_matched": sorted(sc["graded"]["red"]["matched_indices"].keys()),
            "submersion_stats": subm_agg}


def main():
    V11.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[V11 OP] device={device}", flush=True)

    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r8_balanced_splits.json").read_text(encoding="utf-8"))
    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long().numpy()
    x_sem_all = sem_data["X"].float()
    groups_all = [str(g) for g in tcn_data["groups"]]
    views_all = [str(v) for v in tcn_data["views"]]
    water_all = [infer_water_condition_v10(g, v) for g, v in zip(groups_all, views_all)]
    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    folds_all = np.array([int(splits["fold_of_group"][g]) for g in groups_all], dtype=np.int64)

    n = len(y_all)
    d_tcn = np.zeros(n, dtype=np.float32)
    d_sem = np.zeros(n, dtype=np.float32)
    for k in range(5):
        va = np.where(folds_all == k)[0]
        fdir = OOF_FOLDS / f"fold_{k}"
        t_mod, _ = load_tcn_checkpoint(fdir / "motion_tcn_surface.pth", device=device)
        s_mod, _ = load_tcn_checkpoint(fdir / "semantic.pth", device=device)
        with torch.no_grad():
            wl, _ = t_mod(x_all[va].to(device), m_all[va].to(device))
            d_tcn[va] = (wl[:, 1] - wl[:, 0]).cpu().numpy()
            sl, _ = s_mod(x_sem_all[va].unsqueeze(1).to(device))
            d_sem[va] = (sl[:, 1] - sl[:, 0]).cpu().numpy()

    y_sel = y_all[sel_idx]
    f_sel = folds_all[sel_idx]
    g_sel = [groups_all[i] for i in sel_idx]
    w_sel = [water_all[i] for i in sel_idx]
    dt_sel = d_tcn[sel_idx]
    ds_sel = d_sem[sel_idx]
    w_tcn_sel = water_adaptive_tcn_weight(x_all.numpy())[sel_idx]

    nested = {}
    full = {}
    preds = {}  # reg -> dict branch->nested-OOF p arrays on sel
    for name, kw in REGIMES.items():
        pt = np.zeros_like(dt_sel)
        ps = np.zeros_like(ds_sel)
        folds_pt = []
        folds_ps = []
        for k in range(5):
            tr = f_sel != k
            va = f_sel == k
            at, bt = fit_continuous_platt(dt_sel[tr], y_sel[tr], **kw)
            as_, bs = fit_continuous_platt(ds_sel[tr], y_sel[tr], **kw)
            folds_pt.append([at, bt])
            folds_ps.append([as_, bs])
            pt[va] = _sig(at * dt_sel[va] + bt).astype(np.float32)
            ps[va] = _sig(as_ * ds_sel[va] + bs).astype(np.float32)
        atf, btf = fit_continuous_platt(dt_sel, y_sel, **kw)
        asf, bsf = fit_continuous_platt(ds_sel, y_sel, **kw)
        nested[name] = {"tcn": folds_pt, "sem": folds_ps}
        full[name] = {"tcn": [atf, btf], "sem": [asf, bsf]}
        pj = np.array([fuse(a, b, w) for a, b, w in zip(pt, ps, w_tcn_sel)], dtype=np.float32)
        preds[name] = {"tcn": pt, "sem": ps, "joint": pj}

    raw_sel = {"tcn": _sig(dt_sel).astype(np.float32), "sem": _sig(ds_sel).astype(np.float32)}
    raw_sel["joint"] = np.array([fuse(a, b, w) for a, b, w in zip(raw_sel["tcn"], raw_sel["sem"], w_tcn_sel)], dtype=np.float32)

    # --- Leak-free threshold derivation ---
    ops_nested = {}  # (reg, method) -> [op per fold k]
    ops_full = {}    # (reg, method) -> op
    methods = [("platt_map", 1.0), ("oof_tpr_match", 1.0),
               ("oof_fpr_match", 1.0), ("oof_fpr_match", 0.75), ("oof_fpr_match", 0.50)]
    for reg in REGIMES:
        for meth, scale in methods:
            per_fold = []
            for k in range(5):
                tr = f_sel != k
                at, bt = nested[reg]["tcn"][k]
                as_, bs = nested[reg]["sem"][k]
                raw_tr = {b: arr[tr] for b, arr in raw_sel.items()}
                cal_tr = {b: arr[tr] for b, arr in preds[reg].items()}
                per_fold.append(derive_op(meth, raw_tr, cal_tr, y_sel[tr], at=at, bt=bt, as_=as_, bs=bs, scale=scale))
            ops_nested[(reg, meth, scale)] = per_fold
            at, bt = full[reg]["tcn"]
            as_, bs = full[reg]["sem"]
            ops_full[(reg, meth, scale)] = derive_op(meth, raw_sel, preds[reg], y_sel, at=at, bt=bt, as_=as_, bs=bs, scale=scale)
    print("[V11 OP] thresholds derived", flush=True)
    # --- Part 1: E7 13-video replay ---
    specs = build_video_specs()
    m_raw = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_motion.json").read_text(encoding="utf-8")) for s in specs}
    s_raw = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_semantic.json").read_text(encoding="utf-8")) for s in specs}
    cam_path = V11 / "r6_r8_camera_shifts.json"
    assert cam_path.is_file(), "camera cache missing; run v11_batch1_eval.py first"
    cam_data = json.loads(cam_path.read_text(encoding="utf-8"))
    cam_by_sha = {sha: {int(k): tuple(v) for k, v in d.items()} for sha, d in cam_data["shifts"].items()}
    m_conf = {k: enrich_evidence_with_confinement([v])[0] for k, v in m_raw.items()}

    cv_q95 = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                               normal_damping=0.55, passive_guard=True, semantic_person_fallback=False)
    sp_policy = SubmersionPolicy()

    def _run_arm(reg=None, op_key=None, *, cam_subm=False, policy_only=False, pool_hybrid=False):
        """reg=None -> raw baseline. op_key=(method,scale) or None -> legacy DualPolicy."""
        rows_std = []
        subm_neg_y = subm_neg_r = 0
        comb_tot = comb_y = comb_r = t1_tot = t1_y = t1_r = 0
        y_lats, r_lats = [], []
        per_video = {}
        for sp in specs:
            stem = sp["stem"]
            k = sp["fold"]
            use_reg = reg
            if pool_hybrid:
                use_reg = "v10_balanced_a075" if stem in POOL_STEMS else "prior_corr_a020"
            if use_reg:
                at, bt = nested[use_reg]["tcn"][k]
                as_, bs = nested[use_reg]["sem"][k]
                md0 = recalibrate_evidence([m_raw[stem]], t_old=1.0, a_new=at, b_new=bt, is_motion=True)[0]
                sd0 = recalibrate_evidence([s_raw[stem]], t_old=1.0, a_new=as_, b_new=bs, is_motion=False)[0]
                md = enrich_evidence_with_confinement([md0])[0]
            else:
                md, sd0 = m_conf[stem], s_raw[stem]
            if op_key:
                meth, scale = op_key
                op = ops_nested[(use_reg, meth, scale)][k]
                pol, floors = _policy_and_floors(op)
                if policy_only:
                    floors = {}
            else:
                pol, floors = DualPolicy(), {}
            cam_map = cam_by_sha.get(sp["video_sha256"], {}) if cam_subm else None
            res = decide(associate(md["evidence"], sd0["evidence"]), float(md["fps"]), int(md["frame_count"]), pol,
                         vessel_context=True, cross_verify=cv_q95, confinement_aware=True,
                         submersion=sp_policy, water_adaptive=True,
                         decouple_fast_review=True, passive_dual_confirm=True,
                         camera_shifts=cam_map, **floors)
            fps, fc = float(md["fps"]), int(md["frame_count"])
            clean_graded, subm_events = _split_submersion(res)
            row_std = {"video_sha256": sp["video_sha256"], "start_frame": sp["start_frame"], "end_frame": sp["end_frame"],
                       "fps": fps, "frame_count": fc, "events": sp["events"], "event_targets": sp["event_targets"],
                       "group": sp["source_group"], "tier": sp["tier"], "is_pure_negative": sp["is_pure_negative"],
                       "graded": clean_graded}
            rows_std.append(row_std)
            v_my = measure([row_std], "yellow")
            v_mr = measure([row_std], "red")
            v_sy = sum(1 for e in subm_events if e["level"] == "yellow")
            v_sr = sum(1 for e in subm_events if e["level"] == "red")
            if sp["is_pure_negative"]:
                subm_neg_y += v_sy
                subm_neg_r += v_sr
            for ei, em in enumerate(sp["event_meta"]):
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
                hy, hr = hy_iou or hy_subm, hr_iou or hr_subm
                comb_tot += 1
                comb_y += int(hy)
                comb_r += int(hr)
                if hy and hy_lat is not None:
                    y_lats.append(hy_lat)
                if hr and hr_lat is not None:
                    r_lats.append(hr_lat)
                if sp["tier"] == "double_unseen":
                    t1_tot += 1
                    t1_y += int(hy)
                    t1_r += int(hr)
            per_video[stem] = {"yellow_hits": v_my["hits"], "red_hits": v_mr["hits"],
                               "yellow_fa": v_my["false_alerts"], "red_fa": v_mr["false_alerts"],
                               "submersion_yellow_alerts": v_sy, "submersion_red_alerts": v_sr}
        t1_rows = [r for r in rows_std if r["tier"] == "double_unseen"]
        neg_rows = [r for r in rows_std if r["is_pure_negative"]]
        neg_my, neg_mr = measure(neg_rows, "yellow"), measure(neg_rows, "red")
        return {
            "overall_strict_iou": compact_branch({"yellow": measure(rows_std, "yellow"), "red": measure(rows_std, "red")}),
            "tier1_double_unseen_strict_iou": compact_branch({"yellow": measure(t1_rows, "yellow"), "red": measure(t1_rows, "red")}),
            "pure_negative": {"yellow_fa": neg_my["false_alerts"], "yellow_fa_per_min": round(neg_my["false_per_minute"], 3),
                              "red_fa": neg_mr["false_alerts"], "red_fa_per_min": round(neg_mr["false_per_minute"], 3),
                              "submersion_yellow_fa": subm_neg_y, "submersion_red_fa": subm_neg_r},
            "combined": {"events": comb_tot, "yellow_hits": comb_y, "red_hits": comb_r,
                         "tier1_red_hits": t1_r,
                         "median_yellow_latency_s": round(float(statistics.median(y_lats)), 2) if y_lats else None,
                         "median_red_latency_s": round(float(statistics.median(r_lats)), 2) if r_lats else None},
            "per_video": per_video,
        }

    part1 = {
        "E7_v10_baseline": _run_arm(),
        "E7_cam_subm_only": _run_arm(cam_subm=True),
        "prior_corr_a020_old_thr": _run_arm("prior_corr_a020", cam_subm=True),
        "prior_corr_a020_platt_map_policy_only": _run_arm("prior_corr_a020", ("platt_map", 1.0), cam_subm=True, policy_only=True),
        "prior_corr_a020_tpr_policy_only": _run_arm("prior_corr_a020", ("oof_tpr_match", 1.0), cam_subm=True, policy_only=True),
    }
    for meth, scale in methods:
        tag = meth if meth != "oof_fpr_match" else f"oof_fpr_{scale:.2f}x"
        part1[f"prior_corr_a020_{tag}"] = _run_arm("prior_corr_a020", (meth, scale), cam_subm=True)
    for meth, scale in [("platt_map", 1.0), ("oof_tpr_match", 1.0), ("oof_fpr_match", 0.75)]:
        tag = meth if meth != "oof_fpr_match" else "oof_fpr_0.75x"
        part1[f"unweighted_a020_{tag}"] = _run_arm("unweighted_a020", (meth, scale), cam_subm=True)
    for meth in ("platt_map", "oof_tpr_match"):
        part1[f"prior_corr_a075_{meth}"] = _run_arm("prior_corr_a075", (meth, 1.0), cam_subm=True)
    for meth in ("platt_map", "oof_tpr_match"):
        part1[f"pool_hybrid_{meth}"] = _run_arm(None, (meth, 1.0), cam_subm=True, pool_hybrid=True)

    base = part1["E7_v10_baseline"]
    ov, pn = base["overall_strict_iou"], base["pure_negative"]
    assert (ov["yellow"]["hits"], ov["yellow"]["false_alerts"], ov["red"]["hits"], ov["red"]["false_alerts"]) == (11, 572, 8, 43), "E7 baseline parity failed"
    assert base["tier1_double_unseen_strict_iou"]["red"]["hits"] == 4 and pn["red_fa"] == 1
    assert (pn["submersion_yellow_fa"], pn["submersion_red_fa"]) == (1, 0)
    print("[V11 OP] Part 1 done, baseline parity OK", flush=True)
    # --- Part 2: 23-seg maritime (full-fit OOF thresholds) ---
    man23 = json.loads((ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json").read_text(encoding="utf-8"))
    s23 = json.loads((V10 / "semantic_v10.cache.json").read_text(encoding="utf-8"))["rows"]
    m23_raw = json.loads((V10 / "motion_v10_wiseft_newrev.cache.json").read_text(encoding="utf-8"))["rows"]
    assert len(man23) == len(m23_raw) == len(s23) == 23
    labels23 = []
    for m, r in zip(man23, m23_raw, strict=True):
        assert m.get("start_frame", 0) == r["start_frame"] and m.get("end_frame") == r["end_frame"]
        labels23.append(dict(video_sha256=r["video_sha256"], start_frame=r["start_frame"], end_frame=r["end_frame"],
                             events=m["events"], event_targets=m.get("event_targets", []), group=m["group"]))
    m23_wf = enrich_evidence_with_confinement(m23_raw)
    empty_floors = {}
    part2 = {"baseline": _eval_23seg_op(m23_wf, s23, labels23, DualPolicy(), empty_floors, cv=cv_q95, sp=sp_policy)}
    g0 = part2["baseline"]["graded"]
    assert (g0["yellow"]["hits"], g0["yellow"]["false_alerts"], g0["red"]["hits"]) == (4, 100, 0), "23-seg baseline parity failed"

    def _arm23(reg, meth=None, scale=1.0):
        at, bt = full[reg]["tcn"]
        as_, bs = full[reg]["sem"]
        mc = enrich_evidence_with_confinement(recalibrate_evidence(m23_raw, t_old=1.0, a_new=at, b_new=bt, is_motion=True))
        sc = recalibrate_evidence(s23, t_old=1.0, a_new=as_, b_new=bs, is_motion=False)
        if meth:
            pol, floors = _policy_and_floors(ops_full[(reg, meth, scale)])
        else:
            pol, floors = DualPolicy(), {}
        return _eval_23seg_op(mc, sc, labels23, pol, floors, cv=cv_q95, sp=sp_policy)

    part2["prior_corr_a020_old_thr"] = _arm23("prior_corr_a020")
    for meth, scale in methods:
        tag = meth if meth != "oof_fpr_match" else f"oof_fpr_{scale:.2f}x"
        part2[f"prior_corr_a020_{tag}"] = _arm23("prior_corr_a020", meth, scale)
    for meth in ("platt_map", "oof_tpr_match"):
        part2[f"unweighted_a020_{meth}"] = _arm23("unweighted_a020", meth)
    print("[V11 OP] Part 2 done, baseline parity OK", flush=True)

    # --- Part 3: pool-hybrid OOF calibration check ---
    is_pool = np.array([w == "pool_indoor" for w in w_sel])
    hyb = {}
    for b in ("tcn", "sem", "joint"):
        hyb[b] = np.where(is_pool, preds["v10_balanced_a075"][b], preds["prior_corr_a020"][b]).astype(np.float32)

    def _subset_metrics(y_sub, p_sub):
        bm = binary_metrics(y_sub, p_sub)
        t50 = bm.get("thr_50", bm)
        cm = _calibration_metrics(y_sub, p_sub)
        return {"roc_auc": bm["roc_auc"], "bal_acc": t50["balanced_accuracy"], "f1": t50["f1"],
                "fpr": t50["fpr"], "ece": cm["ece"], "mce": cm["mce"], "brier": cm["brier"], "nll": cm["nll"]}

    subsets = {"balanced_1208": np.ones(len(y_sel), dtype=bool)}
    for cond in sorted(set(w_sel)):
        subsets[cond] = np.array([w == cond for w in w_sel])
    part3 = {}
    for sub_name, mask in subsets.items():
        yy = y_sel[mask]
        gg = [g for g, m in zip(g_sel, mask) if m]
        sub = {}
        for b in ("tcn", "semantic", "joint"):
            key = "sem" if b == "semantic" else b
            met = _subset_metrics(yy, hyb[key][mask])
            if len(yy) > 10 and yy.min() != yy.max():
                met["vs_v10_balanced"] = _boot_pair(yy, preds["v10_balanced_a075"][key][mask], hyb[key][mask], gg)
                met["vs_raw_uncal"] = _boot_pair(yy, raw_sel[key][mask], hyb[key][mask], gg)
            sub[b] = met
        part3[sub_name] = sub

    report = {
        "schema_version": "dual_v11_operating_point_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.monotonic() - t0, 2),
        "leak_free": True,
        "full_platt_params": full,
        "nested_platt_params": nested,
        "derived_ops_nested": {f"{r}|{m}|{s}": v for (r, m, s), v in ops_nested.items()},
        "derived_ops_full": {f"{r}|{m}|{s}": v for (r, m, s), v in ops_full.items()},
        "part1_e7": part1,
        "part2_maritime_23seg": part2,
        "part3_pool_hybrid_oof": part3,
    }
    out_p = V11 / "operating_point_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[V11 OP] Completed in {report['runtime_seconds']}s. Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()