"""V11 Batch 1 Zero-Retrain Comparative Evaluation.

Evaluates:
  Part A: Nested 5-fold Platt calibration on frozen V10 OOF logits (Balanced-1208 + 4 water subsets).
  Part B: 13-video R6-R8 strict OOF E7 replay with per-fold Platt & camera_shifts wiring.
  Part C: 23-segment historical maritime regression replay with full Platt calibration.

Writes strictly under outputs/experiments/dual_v11/batch1_report.json.
Zero GPU training, zero threshold tuning, fixed DualPolicy().
"""
from __future__ import annotations

from collections import Counter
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
from drone_rescue.tracking.v3 import estimate_camera_shifts_for_video
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.tim_phase4_metrology_and_cascade import _calibration_metrics
from scripts.v10_eval_r6_r8_long_videos import build_video_specs
from scripts.v10_eval_synergy_and_submersion_fix import _eval_r6_r8_arm, _eval_23seg, _split_submersion
from scripts.v10_train_and_ablate import infer_water_condition_v10
from scripts.v4_oof_calibration_and_ablation import _sigmoid, check_parity, compact_branch, recalibrate_evidence
from scripts.v4_train_and_eval_cross_verify import SUP, binary_metrics
from scripts.v9_train_and_ablate import fit_continuous_platt, water_adaptive_tcn_weight

V10 = ROOT / "outputs/experiments/dual_v10"
V11 = ROOT / "outputs/experiments/dual_v11"
OOF_FOLDS = V10 / "oof_folds"
CACHE_DIR = V10 / "r6_r8_e2e/caches"


def _boot_pair(y, p_base, p_new, groups, n_boot=2000, seed=42):
    """Vectorized paired group-bootstrap for delta-Brier, delta-ECE and delta-NLL (delta = base - new)."""
    y = np.asarray(y, dtype=np.float64)
    pb = np.clip(np.asarray(p_base, dtype=np.float64), 1e-6, 1 - 1e-6)
    pn = np.clip(np.asarray(p_new, dtype=np.float64), 1e-6, 1 - 1e-6)
    uniq = sorted(set(groups))
    G = len(uniq)
    g_id = np.searchsorted(np.array(uniq), np.array(groups))
    sizes = np.bincount(g_id, minlength=G).astype(np.float64)
    g_y = np.bincount(g_id, weights=y, minlength=G)
    gb = np.bincount(g_id, weights=(pb - y) ** 2, minlength=G)
    gn = np.bincount(g_id, weights=(pn - y) ** 2, minlength=G)
    edges = np.linspace(0.0, 1.0, 11)[1:-1]
    bbin = np.digitize(pb, edges)
    nbin = np.digitize(pn, edges)
    GBc = np.zeros((G, 10)); GBp = np.zeros((G, 10)); GBy = np.zeros((G, 10))
    GNc = np.zeros((G, 10)); GNp = np.zeros((G, 10)); GNy = np.zeros((G, 10))
    np.add.at(GBc, (g_id, bbin), 1.0)
    np.add.at(GBp, (g_id, bbin), pb)
    np.add.at(GBy, (g_id, bbin), y)
    np.add.at(GNc, (g_id, nbin), 1.0)
    np.add.at(GNp, (g_id, nbin), pn)
    np.add.at(GNy, (g_id, nbin), y)
    nll_b_i = -(y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))
    nll_n_i = -(y * np.log(pn) + (1.0 - y) * np.log(1.0 - pn))
    gnb = np.bincount(g_id, weights=nll_b_i, minlength=G)
    gnn = np.bincount(g_id, weights=nll_n_i, minlength=G)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(n_boot, G))
    counts = np.zeros((n_boot, G), dtype=np.float64)
    for i in range(n_boot):
        counts[i] = np.bincount(draws[i], minlength=G)
    tot = counts @ sizes
    ysum = counts @ g_y
    valid = (tot > 0) & (ysum > 0) & (ysum < tot)
    counts, tot = counts[valid], tot[valid]
    if len(counts) == 0:
        empty = {"point_delta": 0.0, "ci95": [0.0, 0.0], "verdict": "not_proven"}
        return {"brier": dict(empty), "ece": dict(empty), "nll": dict(empty)}
    db = (counts @ (gb - gn)) / tot
    ece_b = np.abs(counts @ GBy - counts @ GBp).sum(axis=1) / tot
    ece_n = np.abs(counts @ GNy - counts @ GNp).sum(axis=1) / tot
    de = ece_b - ece_n
    dnll = (counts @ (gnb - gnn)) / tot
    out = {}
    ones = np.ones(G)
    tot0 = float(sizes.sum())
    for key, arr, point in (
        ("brier", db, float((gb - gn).sum() / tot0)),
        ("ece", de, float((np.abs(GBy.sum(0) - GBp.sum(0)).sum() - np.abs(GNy.sum(0) - GNp.sum(0)).sum()) / tot0)),
        ("nll", dnll, float((gnb - gnn).sum() / tot0)),
    ):
        lo, hi = np.quantile(arr, [0.025, 0.975])
        out[key] = {
            "point_delta": round(point, 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "verdict": "improvement" if lo > 0 else "regression" if hi < 0 else "not_proven",
            "valid_draws": int(len(arr)),
        }
    ref_de = _calibration_metrics(y, pb)["ece"] - _calibration_metrics(y, pn)["ece"]
    assert abs(out["ece"]["point_delta"] - ref_de) < 5e-4, (
        f"ECE bootstrap point mismatch: {out['ece']['point_delta']} vs reference {ref_de}"
    )
    return out


def main():
    V11.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[V11 Batch 1] Starting evaluation on device={device}...", flush=True)

    # --- Part A: OOF Logits & Nested Platt ---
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

    regimes = {
        "raw_uncal": dict(a_lo=1.0, a_hi=1.0, class_balanced=False, prior_correct=False),
        "v10_balanced_a075": dict(a_lo=0.75, a_hi=2.5, class_balanced=True, prior_correct=False),
        "prior_corr_a075": dict(a_lo=0.75, a_hi=2.5, class_balanced=True, prior_correct=True),
        "unweighted_a075": dict(a_lo=0.75, a_hi=2.5, class_balanced=False, prior_correct=False),
        "prior_corr_a020": dict(a_lo=0.20, a_hi=2.5, class_balanced=True, prior_correct=True),
        "unweighted_a020": dict(a_lo=0.20, a_hi=2.5, class_balanced=False, prior_correct=False),
    }

    nested_params = {}
    full_params = {}
    preds_tcn = {}
    preds_sem = {}
    preds_joint = {}

    sig_v = np.vectorize(_sigmoid)
    for name, kw in regimes.items():
        pt = np.zeros_like(dt_sel)
        ps = np.zeros_like(ds_sel)
        p_tcn_folds = []
        p_sem_folds = []
        if name == "raw_uncal":
            pt = sig_v(dt_sel).astype(np.float32)
            ps = sig_v(ds_sel).astype(np.float32)
            p_tcn_folds = [[1.0, 0.0]] * 5
            p_sem_folds = [[1.0, 0.0]] * 5
            full_params[name] = {"tcn": [1.0, 0.0], "sem": [1.0, 0.0]}
        else:
            for k in range(5):
                tr = f_sel != k
                va = f_sel == k
                at, bt = fit_continuous_platt(dt_sel[tr], y_sel[tr], **kw)
                as_, bs = fit_continuous_platt(ds_sel[tr], y_sel[tr], **kw)
                p_tcn_folds.append([at, bt])
                p_sem_folds.append([as_, bs])
                pt[va] = sig_v(at * dt_sel[va] + bt).astype(np.float32)
                ps[va] = sig_v(as_ * ds_sel[va] + bs).astype(np.float32)
            at_full, bt_full = fit_continuous_platt(dt_sel, y_sel, **kw)
            as_full, bs_full = fit_continuous_platt(ds_sel, y_sel, **kw)
            full_params[name] = {"tcn": [at_full, bt_full], "sem": [as_full, bs_full]}

        nested_params[name] = {"tcn": p_tcn_folds, "sem": p_sem_folds}
        preds_tcn[name] = pt
        preds_sem[name] = ps
        preds_joint[name] = np.array([fuse(a, b, w) for a, b, w in zip(pt, ps, w_tcn_sel)], dtype=np.float32)

    def _eval_subset(y_sub, p_sub, g_sub):
        bm = binary_metrics(y_sub, p_sub)
        t50 = bm.get("thr_50", bm)
        cm = _calibration_metrics(y_sub, p_sub)
        return {
            "roc_auc": bm["roc_auc"],
            "bal_acc": t50["balanced_accuracy"],
            "f1": t50["f1"],
            "fpr": t50["fpr"],
            "ece": cm["ece"],
            "mce": cm["mce"],
            "brier": cm["brier"],
            "nll": cm["nll"],
        }

    part_a = {}
    subsets = {"balanced_1208": np.ones(len(y_sel), dtype=bool)}
    for cond in sorted(set(w_sel)):
        subsets[cond] = np.array([w == cond for w in w_sel])

    for sub_name, mask in subsets.items():
        yy = y_sel[mask]
        gg = [g for g, m in zip(g_sel, mask) if m]
        sub_res = {}
        for branch, p_dict in [("tcn", preds_tcn), ("semantic", preds_sem), ("joint", preds_joint)]:
            branch_res = {}
            for reg in regimes:
                pp = p_dict[reg][mask]
                met = _eval_subset(yy, pp, gg)
                if reg != "v10_balanced_a075" and len(yy) > 10 and yy.min() != yy.max():
                    met["vs_v10_balanced"] = _boot_pair(yy, p_dict["v10_balanced_a075"][mask], pp, gg)
                if reg != "raw_uncal" and len(yy) > 10 and yy.min() != yy.max():
                    met["vs_raw_uncal"] = _boot_pair(yy, p_dict["raw_uncal"][mask], pp, gg)
                branch_res[reg] = met
            sub_res[branch] = branch_res
        part_a[sub_name] = sub_res

    # --- Part B: 13-Video R6-R8 Strict OOF E7 Replay ---
    specs = build_video_specs()
    m_raw = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_motion.json").read_text(encoding="utf-8")) for s in specs}
    s_raw = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_semantic.json").read_text(encoding="utf-8")) for s in specs}

    # Mandatory parity check
    m_parity = {k: recalibrate_evidence([v], t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True)[0] for k, v in m_raw.items()}
    s_parity = {k: recalibrate_evidence([v], t_old=1.0, a_new=1.0, b_new=0.0, is_motion=False)[0] for k, v in s_raw.items()}
    diff_m = max(check_parity([m_raw[k]], [m_parity[k]]) for k in m_raw)
    diff_s = max(check_parity([s_raw[k]], [s_parity[k]]) for k in s_raw)
    assert diff_m < 1e-5 and diff_s < 1e-5, f"Gate replay parity failed: motion={diff_m}, semantic={diff_s}"

    # Camera shifts extraction
    cam_path = V11 / "r6_r8_camera_shifts.json"
    if cam_path.is_file():
        cam_data = json.loads(cam_path.read_text(encoding="utf-8"))
        cam_shifts_by_sha = {sha: {int(k): tuple(v) for k, v in d.items()} for sha, d in cam_data["shifts"].items()}
        cam_stats = cam_data["stats"]
    else:
        cam_shifts_by_sha = {}
        cam_stats = {}
        for sp in specs:
            stem = sp["stem"]
            md = m_raw[stem]
            boxes_by_f = {}
            for o in md["evidence"]:
                boxes_by_f.setdefault(int(o["frame"]), []).append(o["box"])
            shifts = estimate_camera_shifts_for_video(
                sp["video"], start_frame=sp["start_frame"], end_frame=sp["end_frame"],
                sample_hz=10.0, boxes_by_frame=boxes_by_f
            )
            cam_shifts_by_sha[sp["video_sha256"]] = shifts
            nz = [math.hypot(dx, dy) for dx, dy in shifts.values() if dx != 0 or dy != 0]
            cam_stats[stem] = {
                "total_frames": len(shifts),
                "nonzero_frames": len(nz),
                "nonzero_ratio": round(len(nz) / max(len(shifts), 1), 4),
                "median_shift": round(float(statistics.median(nz)), 5) if nz else 0.0,
                "max_shift": round(float(max(nz)), 5) if nz else 0.0,
            }
        cam_data = {
            "shifts": {sha: {str(k): list(v) for k, v in d.items()} for sha, d in cam_shifts_by_sha.items()},
            "stats": cam_stats,
        }
        cam_path.write_text(json.dumps(cam_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    policy = DualPolicy()
    cv_q95 = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                               normal_damping=0.55, passive_guard=True, semantic_person_fallback=False)
    sp_policy = SubmersionPolicy()

    def _run_arm(m_dict, s_dict, *, use_cam_subm=False, use_cam_conf=False, platt_reg=None):
        if platt_reg:
            m_eval = {}
            s_eval = {}
            for sp in specs:
                stem = sp["stem"]
                k = sp["fold"]
                at, bt = nested_params[platt_reg]["tcn"][k]
                as_, bs = nested_params[platt_reg]["sem"][k]
                m_eval[stem] = recalibrate_evidence([m_dict[stem]], t_old=1.0, a_new=at, b_new=bt, is_motion=True)[0]
                s_eval[stem] = recalibrate_evidence([s_dict[stem]], t_old=1.0, a_new=as_, b_new=bs, is_motion=False)[0]
        else:
            m_eval = m_dict
            s_eval = s_dict

        if use_cam_conf:
            m_conf = {k: enrich_evidence_with_confinement([v], camera_shifts_by_sha=cam_shifts_by_sha)[0] for k, v in m_eval.items()}
        else:
            m_conf = {k: enrich_evidence_with_confinement([v])[0] for k, v in m_eval.items()}

        # Custom decide wrapper to pass camera_shifts if use_cam_subm
        rows_std = []
        subm_neg_y = subm_neg_r = 0
        comb_tot = comb_y = comb_r = t1_tot = t1_y = t1_r = 0
        y_lats, r_lats = [], []
        per_video = {}
        for sp in specs:
            stem = sp["stem"]
            md = m_conf[stem]
            sd = s_eval[stem]
            fps = float(md["fps"])
            fc = int(md["frame_count"])
            cam_map = cam_shifts_by_sha.get(sp["video_sha256"], {}) if use_cam_subm else None
            res = decide(
                associate(md["evidence"], sd["evidence"]), fps, fc, policy,
                vessel_context=True, cross_verify=cv_q95, confinement_aware=True,
                submersion=sp_policy, water_adaptive=True,
                decouple_fast_review=True, passive_dual_confirm=True,
                camera_shifts=cam_map,
            )
            clean_graded, subm_events = _split_submersion(res)
            row_std = {
                "video_sha256": sp["video_sha256"], "start_frame": sp["start_frame"], "end_frame": sp["end_frame"],
                "fps": fps, "frame_count": fc, "events": sp["events"], "event_targets": sp["event_targets"],
                "group": sp["source_group"], "tier": sp["tier"], "is_pure_negative": sp["is_pure_negative"],
                "graded": clean_graded,
            }
            rows_std.append(row_std)
            v_my = measure([row_std], "yellow")
            v_mr = measure([row_std], "red")
            v_subm_y = sum(1 for e in subm_events if e["level"] == "yellow")
            v_subm_r = sum(1 for e in subm_events if e["level"] == "red")
            if sp["is_pure_negative"]:
                subm_neg_y += v_subm_y
                subm_neg_r += v_subm_r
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
                hy = hy_iou or hy_subm
                hr = hr_iou or hr_subm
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
            per_video[stem] = {
                "yellow_hits": v_my["hits"], "red_hits": v_mr["hits"],
                "yellow_fa": v_my["false_alerts"], "red_fa": v_mr["false_alerts"],
                "submersion_yellow_alerts": v_subm_y, "submersion_red_alerts": v_subm_r,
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
                "yellow_fa": neg_my["false_alerts"], "yellow_fa_per_min": round(neg_my["false_per_minute"], 3),
                "red_fa": neg_mr["false_alerts"], "red_fa_per_min": round(neg_mr["false_per_minute"], 3),
                "submersion_yellow_fa": subm_neg_y, "submersion_red_fa": subm_neg_r,
            },
            "combined": {
                "events": comb_tot, "yellow_hits": comb_y, "red_hits": comb_r,
                "tier1_events": t1_tot, "tier1_yellow_hits": t1_y, "tier1_red_hits": t1_r,
                "median_yellow_latency_s": round(float(statistics.median(y_lats)), 2) if y_lats else None,
                "median_red_latency_s": round(float(statistics.median(r_lats)), 2) if r_lats else None,
            },
            "per_video": per_video,
        }

    part_b = {
        "E7_v10_baseline": _run_arm(m_raw, s_raw),
        "E7_cam_subm_only": _run_arm(m_raw, s_raw, use_cam_subm=True),
        "E7_cam_subm_and_conf": _run_arm(m_raw, s_raw, use_cam_subm=True, use_cam_conf=True),
        "E7_platt_v10_balanced_a075": _run_arm(m_raw, s_raw, platt_reg="v10_balanced_a075"),
        "E7_platt_prior_corr_a020": _run_arm(m_raw, s_raw, platt_reg="prior_corr_a020"),
        "E7_platt_unweighted_a020": _run_arm(m_raw, s_raw, platt_reg="unweighted_a020"),
        "E7_batch1_combined_prior_corr": _run_arm(m_raw, s_raw, use_cam_subm=True, use_cam_conf=True, platt_reg="prior_corr_a020"),
        "E7_batch1_combined_unweighted": _run_arm(m_raw, s_raw, use_cam_subm=True, use_cam_conf=True, platt_reg="unweighted_a020"),
    }

    # --- Part C: 23-Segment Maritime Regression ---
    # Original dvids_water_rescue mp4s were removed from disk during archive cleanup.
    # Labels are taken from the frozen manifest and joined to frozen cache rows by video_sha256
    # (computed when the videos existed); start/end alignment is asserted per row.
    man23 = json.loads((ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json").read_text(encoding="utf-8"))
    s23 = json.loads((V10 / "semantic_v10.cache.json").read_text(encoding="utf-8"))["rows"]
    m23_wf_raw = json.loads((V10 / "motion_v10_wiseft_newrev.cache.json").read_text(encoding="utf-8"))["rows"]
    assert len(man23) == len(m23_wf_raw) == len(s23) == 23
    labels23 = []
    for m, r in zip(man23, m23_wf_raw, strict=True):
        assert m.get("start_frame", 0) == r["start_frame"] and m.get("end_frame") == r["end_frame"], "manifest/cache interval misalignment"
        labels23.append(dict(video_sha256=r["video_sha256"], start_frame=r["start_frame"], end_frame=r["end_frame"],
                             events=m["events"], event_targets=m.get("event_targets", []), group=m["group"]))
    m23_wf = enrich_evidence_with_confinement(m23_wf_raw)

    part_c = {
        "wiseft_newrev_E7_baseline": _eval_23seg(m23_wf, s23, labels23, policy, decouple=True, passive_dual=True, cv=cv_q95, conf_on=True, sp=sp_policy, w_adapt=True),
    }
    for reg in ("v10_balanced_a075", "prior_corr_a020", "unweighted_a020"):
        at, bt = full_params[reg]["tcn"]
        as_, bs = full_params[reg]["sem"]
        m23_cal = enrich_evidence_with_confinement(recalibrate_evidence(m23_wf_raw, t_old=1.0, a_new=at, b_new=bt, is_motion=True))
        s23_cal = recalibrate_evidence(s23, t_old=1.0, a_new=as_, b_new=bs, is_motion=False)
        part_c[f"wiseft_newrev_E7_{reg}"] = _eval_23seg(m23_cal, s23_cal, labels23, policy, decouple=True, passive_dual=True, cv=cv_q95, conf_on=True, sp=sp_policy, w_adapt=True)

    report = {
        "schema_version": "dual_v11_batch1_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.monotonic() - t_start, 2),
        "gate_parity_max_diff": {"motion": diff_m, "semantic": diff_s},
        "full_platt_params": full_params,
        "nested_platt_params": nested_params,
        "camera_shift_stats": cam_stats,
        "part_a_oof_calibration": part_a,
        "part_b_r6_r8_e7": part_b,
        "part_c_maritime_23seg": part_c,
    }
    out_p = V11 / "batch1_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[V11 Batch 1] Completed in {report['runtime_seconds']}s. Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
