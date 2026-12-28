"""Dual V9 Full Upgrade on R1-R7 pure human-signed dataset (1,777 aligned / 1,049 balanced):
  - Retrains 3-seed multiscale Motion TCN + L2-norm group-weighted Semantic head + purified Normality V9
    (fixes V8_TCN's murky-river wild-swimming shortcut where AUROC was inverted 0.2977 on R7!)
  - Replaces coarse a=0.5 Platt grid with smooth continuous LBFGS OOF Platt calibration
  - Compares TCN-primary fusion: 70/30 vs 60/40 vs wave-SNR-adaptive (ch 10 outer wave speed, TCN >= 60%)
  - Zero-tuning 23-segment historical regression replay across R1..R4 integrating:
      * Idea #1: long-horizon confinement/progression verifier (confinement.py)
      * Idea #2: generalized in-water prolonged submersion watchdog (submersion.py)

Writes strictly under outputs/experiments/dual_v9/.
Does NOT modify configs/dual_v2.json, default weights, or prior dual_v2..v8 directories.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, cross_verify_motion, decide, fuse
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from drone_rescue.temporal.normality import NormalSwimAnomalyModel, save_normality_checkpoint
from drone_rescue.temporal.tcn import MotionEnsemble, load_tcn_checkpoint
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW
from drone_rescue.training.group_balance import compute_group_weights
from scripts.historical_holdouts import protection
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.train_video_clip_head import load_blocked_groups
from scripts.v4_oof_calibration_and_ablation import (
    _sigmoid,
    check_parity,
    compact_branch,
    recalibrate_evidence,
)
from scripts.v4_train_and_eval_cross_verify import (
    CAT,
    MOTION_DET,
    POSE_ONNX,
    REVIEW_DET,
    SEM_DET,
    SUP,
    VESSEL_DET,
    binary_metrics,
    build_purified_normal_manifold,
    extract_branch_cached,
    read_jsonl,
)
from scripts.v5_ssl_pretrain_and_ensemble import SEEDS
from scripts.v7_train_and_ablate import group_macro_metrics, paired_group_bootstrap_ci
from scripts.v8_multi_water_retrain import (
    fit_semantic_l2norm_weighted,
    save_v8_ensemble,
    train_v8_member,
)

OUT = ROOT / "outputs/experiments/dual_v9"
V8_REP = ROOT / "outputs/experiments/dual_v8/multi_water/experiment_report.json"


def infer_water_condition_v9(group: str, view: str) -> str:
    g = group.lower()
    if view == "aerial" or "mobdrone" in g or "dji_" in g:
        return "aerial_sea"
    if any(k in g for k in ("ub7_01", "ub7_03", "ub7_07", "ud_08", "ud_09", "ud_10", "ud_12", "river", "lake")):
        return "river_reservoir_murky"
    if any(k in g for k in (
        "ub7_02", "ub7_04", "ub7_05", "ub7_06", "ub7_08", "ub7_09", "ub7_10",
        "ud_01", "ud_02", "ud_03", "ud_05", "ud_06", "ud_07", "ud_11",
        "pool", "underwa", "swim_safety", "caitou", "randhana",
    )):
        return "pool_indoor"
    return "open_ocean_choppy"


def fit_continuous_platt(
    logits: np.ndarray,
    y: np.ndarray,
    *,
    a_lo: float = 0.75,
    a_hi: float = 2.5,
    reg: float = 0.05,
    class_balanced: bool = True,
    prior_correct: bool = False,
) -> tuple[float, float]:
    """Smooth LBFGS Platt calibration with optional unweighted BCE and analytical prior correction."""
    dt = torch.from_numpy(np.asarray(logits, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    pw = torch.tensor(float(n_neg / n_pos), dtype=torch.float32) if class_balanced else None

    raw_a = torch.nn.Parameter(torch.tensor(0.0))  # softplus/sigmoid-mapped to [a_lo, a_hi]
    b = torch.nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.LBFGS([raw_a, b], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        a = a_lo + (a_hi - a_lo) * torch.sigmoid(raw_a)
        bce = F.binary_cross_entropy_with_logits(a * dt + b, yt, pos_weight=pw)
        penalty = reg * ((a - 1.0) ** 2 + 0.25 * (b ** 2))
        loss = bce + penalty
        loss.backward()
        return loss

    opt.step(closure)
    a_val = float((a_lo + (a_hi - a_lo) * torch.sigmoid(raw_a)).item())
    b_val = float(b.item())
    if class_balanced and prior_correct:
        b_val -= math.log(n_neg / n_pos)
    return round(a_val, 5), round(b_val, 5)


def water_adaptive_tcn_weight(x_win: np.ndarray) -> np.ndarray:
    """Compute per-window TCN weight in [0.60, 0.72] using outer water background speed ch 10.

    Channels 0..7 are appearance stats; 8..15 are optical flow stats where ch 10 is
    outer_speed mean (wave background noise) and ch 15 is excess inner-outer body speed.
    Higher wave noise shifts modestly toward Semantic while strictly keeping TCN >= 0.60.
    """
    wave_bg = np.maximum(x_win[:, :, 10], 0.0).mean(axis=1)
    excess = np.maximum(x_win[:, :, 15], 0.0).mean(axis=1)
    noise_ratio = np.clip((wave_bg - 0.10) / 0.25, 0.0, 1.0)
    # Only lean toward Semantic when wave background actually exceeds/competes with body excess
    dominance = np.clip(wave_bg / (wave_bg + excess + 1e-4), 0.0, 1.0)
    return (0.72 - 0.12 * noise_ratio * dominance).astype(np.float32)


def main() -> None:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r7_balanced_splits.json").read_text(encoding="utf-8"))

    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    prot_groups = set(load_blocked_groups()) | set(prot["group"])
    diag_shas = {r["video_sha256"].lower() for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    prot_shas = {h.lower() for h in prot["hash"]} | diag_shas
    manifold = build_purified_normal_manifold(tcn_data, prot_groups, prot_shas)

    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long()
    f_all = tcn_data["frames"].long()
    x_sem_all = sem_data["X"].float().numpy()
    groups_all = [str(g) for g in tcn_data["groups"]]
    views_all = [str(v) for v in tcn_data["views"]]
    water_all = [infer_water_condition_v9(g, v) for g, v in zip(groups_all, views_all)]
    y_np = y_all.numpy()
    n = len(y_np)

    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    fold_of_group = splits["fold_of_group"]
    folds = np.array([int(fold_of_group[g]) for g in groups_all], dtype=np.int64)

    print(
        f"=== V9 Stage 1: Balanced-{len(sel_idx)} 5-Fold Group-OOF on R1-R7 ({n} aligned, "
        f"max_share={splits['five_fold_balance_capped']['max_train_group_share']:.4f}) ===",
        flush=True,
    )
    d_tcn = np.zeros(n, dtype=np.float32)
    d_sem = np.zeros(n, dtype=np.float32)
    anom_q95_oof = np.zeros(n, dtype=np.float32)
    low_m_oof = np.zeros(n, dtype=bool)

    for k in range(5):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.array([i for i in sel_idx if folds[i] != k], dtype=np.int64)
        va_groups = {groups_all[i] for i in va_idx}
        tr_sw_np = np.array(
            compute_group_weights([groups_all[i] for i in tr_idx], mode="inv_sqrt", max_weight=4.0),
            dtype=np.float32,
        )
        tr_sw = torch.from_numpy(tr_sw_np)

        # 3-seed multiscale scratch TCN (best architecture from V8)
        lt = []
        for sd in SEEDS:
            mt = train_v8_member(
                x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                hidden_dim=64, layers=3, dilations=(1, 2, 4), ssl_ckpt=None, seed=sd + k, device=device,
            )
            with torch.no_grad():
                wl, _ = mt(x_all[va_idx].to(device), m_all[va_idx].to(device))
                lt.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_tcn[va_idx] = np.mean(lt, axis=0)

        # Fold-local purified normality V9 (now includes R7 wild-swimming normal negatives!)
        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in va_groups]
        n_mod = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        n_mod.fit_normal_manifold(
            manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3,
            seed=42 + k, device=device, center_quantile=0.95,
        )
        s_va = n_mod.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
        anom_q95_oof[va_idx] = s_va["anomaly"].cpu().numpy()
        low_m_oof[va_idx] = s_va["low_motion"].cpu().numpy()

        # L2-normalized group-weighted semantic head
        s_mod = fit_semantic_l2norm_weighted(x_sem_all[tr_idx], y_np[tr_idx], tr_sw_np)
        with torch.no_grad():
            sl, _ = s_mod(torch.from_numpy(x_sem_all[va_idx]).unsqueeze(1))
            d_sem[va_idx] = (sl[:, 1] - sl[:, 0]).numpy()
        print(f"  [V9 OOF fold {k+1}/5] tr={len(tr_idx)} va={len(va_idx)} done", flush=True)

    # Smooth continuous LBFGS OOF Platt calibration (no a=0.5 clipping!)
    platt_tcn = fit_continuous_platt(d_tcn[sel_idx], y_np[sel_idx], a_lo=0.75, a_hi=2.5, reg=0.05)
    platt_sem = fit_continuous_platt(d_sem[sel_idx], y_np[sel_idx], a_lo=0.75, a_hi=2.5, reg=0.05)
    print(f"Continuous OOF Platt: TCN={platt_tcn}, Semantic={platt_sem}", flush=True)

    sig_vec = np.vectorize(_sigmoid)
    p_tcn_raw = sig_vec(d_tcn).astype(np.float32)
    p_tcn_cal = sig_vec(platt_tcn[0] * d_tcn + platt_tcn[1]).astype(np.float32)
    p_sem_raw = sig_vec(d_sem).astype(np.float32)
    p_sem_cal = sig_vec(platt_sem[0] * d_sem + platt_sem[1]).astype(np.float32)

    p_joint_70 = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_tcn_cal, p_sem_cal)], dtype=np.float32)
    p_joint_60 = np.array([fuse(float(a), float(b), 0.60) for a, b in zip(p_tcn_cal, p_sem_cal)], dtype=np.float32)
    w_adapt = water_adaptive_tcn_weight(x_all.numpy())
    p_joint_adapt = np.array(
        [fuse(float(a), float(b), float(w)) for a, b, w in zip(p_tcn_cal, p_sem_cal, w_adapt)],
        dtype=np.float32,
    )

    cv_q95 = CrossVerifyPolicy(
        anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
        normal_damping=0.55, passive_guard=True, semantic_person_fallback=True,
    )
    p_tcn_cv = np.array([
        cross_verify_motion(float(p), float(sa), yellow=0.60, low_motion=bool(lm), cv=cv_q95)["effective_risk"]
        for p, sa, lm in zip(p_tcn_cal, anom_q95_oof, low_m_oof)
    ], dtype=np.float32)
    p_joint_adapt_cv = np.array(
        [fuse(float(a), float(b), float(w)) for a, b, w in zip(p_tcn_cv, p_sem_cal, w_adapt)],
        dtype=np.float32,
    )

    model_scores = {
        "V9_TCN_raw": p_tcn_raw,
        "V9_TCN_cal": p_tcn_cal,
        "V9_Semantic_raw": p_sem_raw,
        "V9_Semantic_cal": p_sem_cal,
        "V9_Joint_70_30_cal": p_joint_70,
        "V9_Joint_60_40_cal": p_joint_60,
        "V9_Joint_water_adaptive_cal": p_joint_adapt,
        "V9_Joint_water_adaptive_q95cv": p_joint_adapt_cv,
    }
    bal_groups = [groups_all[i] for i in sel_idx]
    oof_balanced = {k: binary_metrics(y_np[sel_idx], s[sel_idx]) for k, s in model_scores.items()}
    oof_group_macro = {k: group_macro_metrics(y_np, s, groups_all, thr=0.50) for k, s in model_scores.items()}

    # Per-water-condition OOF breakdown (now includes river_reservoir_murky with BOTH y0 & y1!)
    oof_water: dict[str, dict] = {}
    for wc in sorted(set(water_all)):
        mask = np.array([w == wc for w in water_all])
        if y_np[mask].min() == y_np[mask].max():
            continue
        oof_water[wc] = {
            "count": int(mask.sum()),
            "pos": int((y_np[mask] == 1).sum()),
            "neg": int((y_np[mask] == 0).sum()),
            "V9_TCN_cal": binary_metrics(y_np[mask], p_tcn_cal[mask]),
            "V9_Semantic_cal": binary_metrics(y_np[mask], p_sem_cal[mask]),
            "V9_Joint_70_30_cal": binary_metrics(y_np[mask], p_joint_70[mask]),
            "V9_Joint_water_adaptive_cal": binary_metrics(y_np[mask], p_joint_adapt[mask]),
        }

    # R7 per-video OOF breakdown (verifying ub7_01/03/07 wild-swimming shortcut fix!)
    r7_mask = np.array([g.startswith("user_batch_r7:") for g in groups_all])
    r7_oof_summary = {
        "count": int(r7_mask.sum()),
        "pos": int((y_np[r7_mask] == 1).sum()),
        "neg": int((y_np[r7_mask] == 0).sum()),
        "V9_TCN_cal": binary_metrics(y_np[r7_mask], p_tcn_cal[r7_mask]),
        "V9_Semantic_cal": binary_metrics(y_np[r7_mask], p_sem_cal[r7_mask]),
        "V9_Joint_70_30_cal": binary_metrics(y_np[r7_mask], p_joint_70[r7_mask]),
        "V9_Joint_water_adaptive_cal": binary_metrics(y_np[r7_mask], p_joint_adapt[r7_mask]),
        "per_video": {},
    }
    for g in sorted({groups_all[i] for i in np.where(r7_mask)[0]}):
        gi = np.array([gg == g for gg in groups_all])
        yk = y_np[gi]
        r7_oof_summary["per_video"][g] = {
            "count": int(gi.sum()),
            "label": int(yk[0]),
            "tcn_cal_mean": round(float(p_tcn_cal[gi].mean()), 4),
            "sem_cal_mean": round(float(p_sem_cal[gi].mean()), 4),
            "joint_adapt_mean": round(float(p_joint_adapt[gi].mean()), 4),
            "tcn_acc_50": round(float(((p_tcn_cal[gi] >= 0.5) == yk).mean()), 4),
            "sem_acc_50": round(float(((p_sem_cal[gi] >= 0.5) == yk).mean()), 4),
            "joint_adapt_acc_50": round(float(((p_joint_adapt[gi] >= 0.5) == yk).mean()), 4),
        }

    boot_ci = {
        "V9_TCN_cal": paired_group_bootstrap_ci(y_np[sel_idx], p_tcn_cal[sel_idx], None, bal_groups),
        "V9_Joint_70_30_cal": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_70[sel_idx], None, bal_groups),
        "V9_Joint_water_adaptive_cal": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_adapt[sel_idx], None, bal_groups),
        "delta_adapt_minus_70_30": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_adapt[sel_idx], p_joint_70[sel_idx], bal_groups),
        "delta_joint70_minus_tcn": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_70[sel_idx], p_tcn_cal[sel_idx], bal_groups),
    }

    print(f"\n=== V9 BALANCED-{len(sel_idx)} OOF SUMMARY ===")
    for k, m in oof_balanced.items():
        t50 = m["thr_50"]
        gm = oof_group_macro[k]
        print(
            f"{k:32s} | AUC={m['roc_auc']:.4f} | BalAcc={t50['balanced_accuracy']*100:5.2f}% "
            f"Rec={t50['recall']*100:5.2f}% F1={t50['f1']:.4f} | grpMacro={gm['group_macro_bal_acc']*100:5.2f}%",
            flush=True,
        )
    print("\n=== V9 R7 OOF (verifying wild-swim shortcut fix) ===")
    for k in ("V9_TCN_cal", "V9_Semantic_cal", "V9_Joint_70_30_cal", "V9_Joint_water_adaptive_cal"):
        m = r7_oof_summary[k]
        t50 = m["thr_50"]
        print(
            f"{k:32s} | AUC={m['roc_auc']:.4f} | BalAcc={t50['balanced_accuracy']*100:5.2f}% "
            f"Rec={t50['recall']*100:5.2f}% FPR={t50['fpr']*100:5.2f}%",
            flush=True,
        )

    # Stage 2: Full Balanced-1049 Checkpoints
    print(f"\n=== V9 Stage 2: Saving full balanced-{len(sel_idx)} checkpoints ===", flush=True)
    full_groups = [groups_all[i] for i in sel_idx]
    full_sw_np = np.array(splits["sample_weights_balanced"], dtype=np.float32)
    full_sw = torch.from_numpy(full_sw_np)

    full_members = [
        train_v8_member(
            x_all[sel_idx], m_all[sel_idx], y_all[sel_idx], f_all[sel_idx], full_sw,
            hidden_dim=64, layers=3, dilations=(1, 2, 4), ssl_ckpt=None, seed=sd, device=device,
        )
        for sd in SEEDS
    ]
    surf_p = OUT / "motion_tcn_v9_surface.pth"
    aer_p = OUT / "motion_tcn_v9_aerial.pth"
    save_v8_ensemble(full_members, surf_p, branch="surface", hidden_dim=64, layers=3, dilations=(1, 2, 4), all_groups=full_groups, ssl_sha="")
    save_v8_ensemble(full_members, aer_p, branch="aerial", hidden_dim=64, layers=3, dilations=(1, 2, 4), all_groups=full_groups, ssl_sha="")
    chk_m, _ = load_tcn_checkpoint(surf_p, device="cpu")
    assert isinstance(chk_m, MotionEnsemble) and len(chk_m.members) == 3

    norm_full = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
    norm_stats = norm_full.fit_normal_manifold(manifold["x"], epochs=40, batch_size=64, lr=2e-3, seed=42, device=device, center_quantile=0.95)
    norm_p = OUT / "normality_v9.pth"
    save_normality_checkpoint(
        norm_full,
        norm_p,
        meta={"num_windows": len(manifold["x"]), "center_quantile": 0.95, "fit_stats": norm_stats, "training_groups": sorted(set(manifold["groups"])), "diagnostic_only": True},
    )

    full_sem = fit_semantic_l2norm_weighted(x_sem_all[sel_idx], y_np[sel_idx], full_sw_np)
    sem_p = OUT / "semantic_v9.pth"
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in full_sem.state_dict().items()},
        "feature_profile": VIDEO_CLIP_PROFILE,
        "feature_dim": VIDEO_CLIP_DIM,
        "window": VIDEO_CLIP_WINDOW,
        "min_length": 3,
        "dilations": (1,),
        "motion_transform": VIDEO_CLIP_PROFILE,
        "temperature": 1.0,
        "branch": "surface",
        "ensemble_size": 1,
        "member_sha256": [],
        "training_groups": sorted(set(full_groups)),
        "diagnostic_only": True,
    }, sem_p)
    del full_members, chk_m, full_sem, norm_full
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # Stage 3: Zero-Tuning 23-Segment Historical Regression Replay
    print("\n=== V9 Stage 3: 23-Segment Historical Regression (NO tuning) ===", flush=True)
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

    m_cache = extract_branch_cached(
        OUT / "motion_v9.cache.json", "motion_v9", items,
        dict(detector_weights=MOTION_DET, temporal_weights=surf_p, aerial_weights=aer_p, normality_weights=norm_p,
             review_weights=REVIEW_DET, pose_weights=POSE_ONNX, vessel_weights=VESSEL_DET,
             confidence=0.18, tracking_confidence=0.06, cooperative=True, imgsz=640, tiled=True,
             tile_grid=2, review_scale=3, temporal_weight=0.85),
        device=str(device),
    )
    s_cache = extract_branch_cached(
        OUT / "semantic_v9.cache.json", "semantic_v9", items,
        dict(detector_weights=SEM_DET, temporal_weights=sem_p, confidence=0.18, tracking_confidence=0.06,
             cooperative=True, imgsz=640, tiled=True, tile_grid=2),
        device=str(device),
    )

    m_orig, s_orig = m_cache["rows"], s_cache["rows"]
    diff_m = check_parity(m_orig, recalibrate_evidence(m_orig, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True))
    diff_s = check_parity(s_orig, recalibrate_evidence(s_orig, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=False))
    if max(diff_m, diff_s) >= 5e-4:
        raise RuntimeError(f"Parity failed: motion={diff_m}, semantic={diff_s}")

    m_c1 = recalibrate_evidence(m_orig, t_old=1.0, a_new=platt_tcn[0], b_new=platt_tcn[1], is_motion=True)
    s_c1 = recalibrate_evidence(s_orig, t_old=1.0, a_new=platt_sem[0], b_new=platt_sem[1], is_motion=False)
    m_c1_conf = enrich_evidence_with_confinement(m_c1)

    policy = DualPolicy()
    subm_pol = SubmersionPolicy()
    reg_arms = [
        ("R1_v9_raw_no_cv", m_orig, s_orig, None, False, None),
        ("R2_v9_cont_platt_cv_fb", m_c1, s_c1, cv_q95, False, None),
        ("R3_v9_cont_platt_cv_fb_idea1", m_c1_conf, s_c1, cv_q95, True, None),
        ("R4_v9_cont_platt_cv_fb_idea1_idea2", m_c1_conf, s_c1, cv_q95, True, subm_pol),
    ]

    reg_results = {}
    for name, ms, ss, cv, conf_on, sp in reg_arms:
        eval_rows = []
        quad_cnt = Counter()
        subm_agg = Counter()
        for a, b in zip(ms, ss, strict=True):
            meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
            meta["motion_result"] = decide(
                associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy,
                vessel_context=True, cross_verify=cv, confinement_aware=conf_on, submersion=sp,
            )
            meta["semantic_result"] = decide(
                associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy,
                semantic_internal=True, vessel_context=True,
            )
            g_res = decide(
                associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy,
                vessel_context=True, cross_verify=cv, confinement_aware=conf_on, submersion=sp,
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
        reg_results[name] = {
            "motion": compact_branch(sc["motion_result"]),
            "semantic": compact_branch(sc["semantic_result"]),
            "graded": compact_branch(sc["graded"]),
            "yellow_matched": list(sc["graded"]["yellow"]["matched_indices"].keys()),
            "red_matched": list(sc["graded"]["red"]["matched_indices"].keys()),
            "cv_quadrant_counts": dict(quad_cnt),
            "submersion_stats": dict(subm_agg) if sp is not None else {},
        }

    v8_ref = json.loads(V8_REP.read_text(encoding="utf-8")) if V8_REP.is_file() else {}
    report = {
        "schema_version": "dual_v9_r1_r7_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "thresholds_tuned_on_regression": False,
        "dataset": {
            "all_aligned": n,
            "balanced_count": int(len(sel_idx)),
            "balanced_pos": splits["balanced_pos"],
            "balanced_neg": splits["balanced_neg"],
            "max_train_group_share": splits["five_fold_balance_capped"]["max_train_group_share"],
            "normal_manifold_count": int(len(manifold["x"])),
        },
        "parity_max_abs_diff": {"motion_v9": diff_m, "semantic_v9": diff_s},
        "calibrations_continuous_oof": {"V9_TCN_platt": list(platt_tcn), "V9_Semantic_platt": list(platt_sem)},
        "water_adaptive_weight_summary": {
            "min": round(float(w_adapt.min()), 4),
            "mean": round(float(w_adapt.mean()), 4),
            "max": round(float(w_adapt.max()), 4),
        },
        "v8_reference_oof_balanced_841": {
            k: v8_ref.get("oof_balanced_841", {}).get(k)
            for k in ("V8c_multiscale_scratch_3seed", "V8_semantic_l2norm_C1", "V8_joint_70_30_C1")
        },
        "oof_balanced_1049": oof_balanced,
        "oof_group_macro": oof_group_macro,
        "oof_by_water_condition": oof_water,
        "oof_r7_breakdown": r7_oof_summary,
        "bootstrap_ci_95_balanced_1049": boot_ci,
        "regression_23seg_v9": reg_results,
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    (OUT / "experiment_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== 23-SEGMENT REGRESSION SUMMARY (V9, fixed DualPolicy, NO tuning) ===")
    for k, r in reg_results.items():
        g = r["graded"]
        sub_s = f" | subm={r['submersion_stats']}" if r["submersion_stats"] else ""
        print(
            f"{k:36s} | Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | "
            f"R {g['red']['hits']}/9 FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m){sub_s}",
            flush=True,
        )


if __name__ == "__main__":
    main()
