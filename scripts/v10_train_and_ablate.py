"""Dual V10 Full Retrain on R1-R8 pure human-signed dataset (with R8 outdoor normal-swim/diving hard negs):
  - Retrains 3-seed multiscale Motion TCN + L2-norm group-weighted Semantic head + purified Normality V10
  - Smooth continuous LBFGS OOF Platt calibration
  - Evaluates 70/30 vs 60/40 vs wave-SNR water-adaptive fusion + q95 cross-verification
  - Reports per-water-condition breakdown (explicitly checking river_reservoir_murky TCN FPR drop!)
  - Saves checkpoints under outputs/experiments/dual_v10/

Does NOT modify configs/dual_v2.json, default weights, or prior dual_v2..v9 directories.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, cross_verify_motion, fuse
from drone_rescue.temporal.normality import NormalSwimAnomalyModel, save_normality_checkpoint
from drone_rescue.temporal.tcn import MotionEnsemble, load_tcn_checkpoint
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW
from drone_rescue.training.group_balance import compute_group_weights
from scripts.historical_holdouts import protection
from scripts.train_video_clip_head import load_blocked_groups
from scripts.v4_oof_calibration_and_ablation import _sigmoid
from scripts.v4_train_and_eval_cross_verify import (
    CAT,
    SUP,
    binary_metrics,
    build_purified_normal_manifold,
    read_jsonl,
)
from scripts.v5_ssl_pretrain_and_ensemble import SEEDS
from scripts.v7_train_and_ablate import group_macro_metrics, paired_group_bootstrap_ci
from scripts.v8_multi_water_retrain import (
    fit_semantic_l2norm_weighted,
    save_v8_ensemble,
    train_v8_member,
)
from scripts.v9_train_and_ablate import (
    fit_continuous_platt,
    infer_water_condition_v9,
    water_adaptive_tcn_weight,
)

OUT = ROOT / "outputs/experiments/dual_v10"
V9_REP = ROOT / "outputs/experiments/dual_v9/experiment_report.json"


def infer_water_condition_v10(group: str, view: str) -> str:
    g = group.lower()
    if "ub8_06" in g:
        return "open_ocean_choppy"
    if any(k in g for k in ("ub8_01", "ub8_02", "ub8_03", "ub8_04", "ub8_05")):
        return "river_reservoir_murky"
    return infer_water_condition_v9(group, view)


def main() -> None:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r8_balanced_splits.json").read_text(encoding="utf-8"))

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
    water_all = [infer_water_condition_v10(g, v) for g, v in zip(groups_all, views_all)]
    y_np = y_all.numpy()
    n = len(y_np)

    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    fold_of_group = splits["fold_of_group"]
    folds = np.array([int(fold_of_group[g]) for g in groups_all], dtype=np.int64)

    print(
        f"=== V10 Stage 1: Balanced-{len(sel_idx)} 5-Fold Group-OOF on R1-R8 ({n} aligned, "
        f"pos={splits['balanced_pos']}, neg={splits['balanced_neg']}, "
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

        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in va_groups]
        n_mod = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        n_mod.fit_normal_manifold(
            manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3,
            seed=42 + k, device=device, center_quantile=0.95,
        )
        s_va = n_mod.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
        anom_q95_oof[va_idx] = s_va["anomaly"].cpu().numpy()
        low_m_oof[va_idx] = s_va["low_motion"].cpu().numpy()

        s_mod = fit_semantic_l2norm_weighted(x_sem_all[tr_idx], y_np[tr_idx], tr_sw_np)
        with torch.no_grad():
            sl, _ = s_mod(torch.from_numpy(x_sem_all[va_idx]).unsqueeze(1))
            d_sem[va_idx] = (sl[:, 1] - sl[:, 0]).numpy()
        print(f"  [V10 OOF fold {k+1}/5] tr={len(tr_idx)} va={len(va_idx)} done", flush=True)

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
        "V10_TCN_raw": p_tcn_raw,
        "V10_TCN_cal": p_tcn_cal,
        "V10_Semantic_raw": p_sem_raw,
        "V10_Semantic_cal": p_sem_cal,
        "V10_Joint_70_30_cal": p_joint_70,
        "V10_Joint_60_40_cal": p_joint_60,
        "V10_Joint_water_adaptive_cal": p_joint_adapt,
        "V10_Joint_water_adaptive_q95cv": p_joint_adapt_cv,
    }
    bal_groups = [groups_all[i] for i in sel_idx]
    oof_balanced = {k: binary_metrics(y_np[sel_idx], s[sel_idx]) for k, s in model_scores.items()}
    oof_group_macro = {k: group_macro_metrics(y_np, s, groups_all, thr=0.50) for k, s in model_scores.items()}

    oof_water: dict[str, dict] = {}
    for wc in sorted(set(water_all)):
        mask = np.array([w == wc for w in water_all])
        if y_np[mask].min() == y_np[mask].max():
            continue
        oof_water[wc] = {
            "count": int(mask.sum()),
            "pos": int((y_np[mask] == 1).sum()),
            "neg": int((y_np[mask] == 0).sum()),
            "V10_TCN_cal": binary_metrics(y_np[mask], p_tcn_cal[mask]),
            "V10_Semantic_cal": binary_metrics(y_np[mask], p_sem_cal[mask]),
            "V10_Joint_70_30_cal": binary_metrics(y_np[mask], p_joint_70[mask]),
            "V10_Joint_water_adaptive_cal": binary_metrics(y_np[mask], p_joint_adapt[mask]),
        }

    # R7+R8 combined breakdown
    r78_mask = np.array([g.startswith(("user_batch_r7:", "user_normal_r8:")) for g in groups_all])
    r8_mask = np.array([g.startswith("user_normal_r8:") for g in groups_all])
    r78_summary = {
        "count": int(r78_mask.sum()),
        "pos": int((y_np[r78_mask] == 1).sum()),
        "neg": int((y_np[r78_mask] == 0).sum()),
        "r8_neg_count": int(r8_mask.sum()),
        "r8_tcn_fpr_50": round(float((p_tcn_cal[r8_mask] >= 0.5).mean()), 4) if r8_mask.any() else None,
        "r8_sem_fpr_50": round(float((p_sem_cal[r8_mask] >= 0.5).mean()), 4) if r8_mask.any() else None,
        "r8_joint_adapt_fpr_50": round(float((p_joint_adapt[r8_mask] >= 0.5).mean()), 4) if r8_mask.any() else None,
        "V10_TCN_cal": binary_metrics(y_np[r78_mask], p_tcn_cal[r78_mask]),
        "V10_Semantic_cal": binary_metrics(y_np[r78_mask], p_sem_cal[r78_mask]),
        "V10_Joint_water_adaptive_cal": binary_metrics(y_np[r78_mask], p_joint_adapt[r78_mask]),
    }
    r8_per_video = {}
    for g in sorted({groups_all[i] for i in np.where(r8_mask)[0]}):
        gi = np.array([gg == g for gg in groups_all])
        r8_per_video[g] = {
            "count": int(gi.sum()),
            "tcn_cal_mean": round(float(p_tcn_cal[gi].mean()), 4),
            "sem_cal_mean": round(float(p_sem_cal[gi].mean()), 4),
            "joint_adapt_mean": round(float(p_joint_adapt[gi].mean()), 4),
            "tcn_fpr_50": round(float((p_tcn_cal[gi] >= 0.5).mean()), 4),
            "sem_fpr_50": round(float((p_sem_cal[gi] >= 0.5).mean()), 4),
            "joint_adapt_fpr_50": round(float((p_joint_adapt[gi] >= 0.5).mean()), 4),
        }

    boot_ci = {
        "V10_TCN_cal": paired_group_bootstrap_ci(y_np[sel_idx], p_tcn_cal[sel_idx], None, bal_groups),
        "V10_Joint_water_adaptive_cal": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_adapt[sel_idx], None, bal_groups),
        "delta_adapt_minus_70_30": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_adapt[sel_idx], p_joint_70[sel_idx], bal_groups),
        "delta_joint_adapt_minus_tcn": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_adapt[sel_idx], p_tcn_cal[sel_idx], bal_groups),
    }

    print(f"\n=== V10 BALANCED-{len(sel_idx)} OOF SUMMARY ===")
    for k, m in oof_balanced.items():
        t50 = m["thr_50"]
        gm = oof_group_macro[k]
        print(
            f"{k:32s} | AUC={m['roc_auc']:.4f} | BalAcc={t50['balanced_accuracy']*100:5.2f}% "
            f"Rec={t50['recall']*100:5.2f}% FPR={t50['fpr']*100:5.2f}% F1={t50['f1']:.4f} | grpMacro={gm['group_macro_bal_acc']*100:5.2f}%",
            flush=True,
        )
    if "river_reservoir_murky" in oof_water:
        rm = oof_water["river_reservoir_murky"]
        print(f"\n=== river_reservoir_murky (n={rm['count']}, pos={rm['pos']}, neg={rm['neg']}) ===")
        for k in ("V10_TCN_cal", "V10_Semantic_cal", "V10_Joint_70_30_cal", "V10_Joint_water_adaptive_cal"):
            m = rm[k]
            print(f"  {k:30s} | AUC={m['roc_auc']:.4f} | BalAcc={m['thr_50']['balanced_accuracy']*100:5.2f}% | FPR={m['thr_50']['fpr']*100:5.2f}%", flush=True)

    # Stage 2: Full balanced checkpoints
    print(f"\n=== V10 Stage 2: Saving full balanced-{len(sel_idx)} checkpoints ===", flush=True)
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
    surf_p = OUT / "motion_tcn_v10_surface.pth"
    aer_p = OUT / "motion_tcn_v10_aerial.pth"
    save_v8_ensemble(full_members, surf_p, branch="surface", hidden_dim=64, layers=3, dilations=(1, 2, 4), all_groups=full_groups, ssl_sha="")
    save_v8_ensemble(full_members, aer_p, branch="aerial", hidden_dim=64, layers=3, dilations=(1, 2, 4), all_groups=full_groups, ssl_sha="")
    chk_m, _ = load_tcn_checkpoint(surf_p, device="cpu")
    assert isinstance(chk_m, MotionEnsemble) and len(chk_m.members) == 3

    norm_full = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
    norm_stats = norm_full.fit_normal_manifold(manifold["x"], epochs=40, batch_size=64, lr=2e-3, seed=42, device=device, center_quantile=0.95)
    norm_p = OUT / "normality_v10.pth"
    save_normality_checkpoint(
        norm_full,
        norm_p,
        meta={"num_windows": len(manifold["x"]), "center_quantile": 0.95, "fit_stats": norm_stats, "training_groups": sorted(set(manifold["groups"])), "diagnostic_only": True},
    )

    full_sem = fit_semantic_l2norm_weighted(x_sem_all[sel_idx], y_np[sel_idx], full_sw_np)
    sem_p = OUT / "semantic_v10.pth"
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

    v9_ref = json.loads(V9_REP.read_text(encoding="utf-8")) if V9_REP.is_file() else {}
    report = {
        "schema_version": "dual_v10_r1_r8_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "dataset": {
            "all_aligned": n,
            "balanced_count": int(len(sel_idx)),
            "balanced_pos": splits["balanced_pos"],
            "balanced_neg": splits["balanced_neg"],
            "max_train_group_share": splits["five_fold_balance_capped"]["max_train_group_share"],
            "normal_manifold_count": int(len(manifold["x"])),
        },
        "calibrations_continuous_oof": {"V10_TCN_platt": list(platt_tcn), "V10_Semantic_platt": list(platt_sem)},
        "v9_reference_oof_balanced_1049": v9_ref.get("oof_balanced_1049", {}),
        "v9_reference_murky": v9_ref.get("oof_by_water_condition", {}).get("river_reservoir_murky", {}),
        "oof_balanced": oof_balanced,
        "oof_group_macro": oof_group_macro,
        "oof_by_water_condition": oof_water,
        "oof_r7_r8_summary": r78_summary,
        "oof_r8_per_video": r8_per_video,
        "bootstrap_ci_95": boot_ci,
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    (OUT / "oof_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT / 'oof_report.json'} in {report['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
