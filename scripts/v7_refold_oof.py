"""Fast, exact recomputation of dual_v7 5-fold Group-OOF metrics & OOF-only Platt calibration
on the fixed balanced 5-fold split (pos=80/80/80/80/79, neg=89/88/88/88/89).

Reuses the existing SSL encoder (`ssl_encoder_v7.pth`), full balanced-841 checkpoints, and
23-segment regression caches (`motion_v7.cache.json`, `semantic_v7.cache.json`) with ZERO
threshold tuning on regression. Updates `outputs/experiments/dual_v7/experiment_report.json`.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, cross_verify_motion, decide, fuse
from drone_rescue.temporal.normality import NormalSwimAnomalyModel
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.training.group_balance import compute_group_weights
from scripts.historical_holdouts import protection
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.train_video_clip_head import load_blocked_groups
from scripts.v4_oof_calibration_and_ablation import (
    _sigmoid,
    check_parity,
    compact_branch,
    fit_balanced_platt,
    recalibrate_evidence,
)
from scripts.v4_train_and_eval_cross_verify import (
    CAT,
    SUP,
    binary_metrics,
    build_purified_normal_manifold,
    fit_semantic_head,
    read_jsonl,
)
from scripts.v5_ssl_pretrain_and_ensemble import SEEDS
from scripts.v7_train_and_ablate import (
    OUT,
    V5_OUT,
    group_macro_metrics,
    paired_group_bootstrap_ci,
    train_v7_member,
)


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ssl_ckpt = torch.load(OUT / "ssl_encoder_v7.pth", map_location="cpu", weights_only=False)
    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r6_balanced_splits.json").read_text(encoding="utf-8"))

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
    y_np = y_all.numpy()
    n = len(y_np)

    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    fold_of_group = splits["fold_of_group"]
    folds = np.array([int(fold_of_group[g]) for g in groups_all], dtype=np.int64)

    # Zero-shot V5b (R1-R4) reference
    v5_surf, _ = load_tcn_checkpoint(V5_OUT / "motion_tcn_v5_surface.pth", device=device)
    v5_aer, _ = load_tcn_checkpoint(V5_OUT / "motion_tcn_v5_aerial.pth", device=device)
    d_v5b_ref = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for vw, mod in (("surface", v5_surf), ("aerial", v5_aer)):
            idxs = [i for i in range(n) if views_all[i] == vw]
            if not idxs:
                continue
            bx, bm = x_all[idxs].to(device), m_all[idxs].to(device)
            outs = []
            for s in range(0, len(bx), 64):
                wl, _ = mod(bx[s : s + 64], bm[s : s + 64])
                outs.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
            for ii, dl in zip(idxs, np.concatenate(outs), strict=True):
                d_v5b_ref[ii] = float(dl)
    del v5_surf, v5_aer

    d_v7a = np.zeros(n, dtype=np.float32)
    d_v7b = np.zeros(n, dtype=np.float32)
    d_v7c = np.zeros(n, dtype=np.float32)
    d_sem = np.zeros(n, dtype=np.float32)
    anom_q95_oof = np.zeros(n, dtype=np.float32)
    low_m_oof = np.zeros(n, dtype=bool)

    print("=== Recomputing V7 5-fold Group-OOF on FIXED balanced folds ===", flush=True)
    for k in range(5):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.array([i for i in sel_idx if folds[i] != k], dtype=np.int64)
        va_groups = {groups_all[i] for i in va_idx}
        tr_sw = torch.tensor(compute_group_weights([groups_all[i] for i in tr_idx], mode="inv_sqrt", max_weight=4.0), dtype=torch.float32)

        m_a = train_v7_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                              ssl_ckpt=None, use_aug=False, seed=42 + k, device=device)
        with torch.no_grad():
            wl, _ = m_a(x_all[va_idx].to(device), m_all[va_idx].to(device))
            d_v7a[va_idx] = (wl[:, 1] - wl[:, 0]).cpu().numpy()

        lb = []
        for sd in SEEDS:
            mb = train_v7_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                                 ssl_ckpt=None, use_aug=True, seed=sd + k, device=device)
            with torch.no_grad():
                wl, _ = mb(x_all[va_idx].to(device), m_all[va_idx].to(device))
                lb.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_v7b[va_idx] = np.mean(lb, axis=0)

        lc = []
        for sd in SEEDS:
            mc = train_v7_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                                 ssl_ckpt=ssl_ckpt, use_aug=True, seed=sd + k, device=device)
            with torch.no_grad():
                wl, _ = mc(x_all[va_idx].to(device), m_all[va_idx].to(device))
                lc.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_v7c[va_idx] = np.mean(lc, axis=0)

        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in va_groups]
        n_mod = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        n_mod.fit_normal_manifold(manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3, seed=42 + k, device=device, center_quantile=0.95)
        s_va = n_mod.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
        anom_q95_oof[va_idx] = s_va["anomaly"].cpu().numpy()
        low_m_oof[va_idx] = s_va["low_motion"].cpu().numpy()

        s_mod = fit_semantic_head(x_sem_all[tr_idx], y_np[tr_idx])
        with torch.no_grad():
            sl, _ = s_mod(torch.from_numpy(x_sem_all[va_idx]).unsqueeze(1))
            d_sem[va_idx] = (sl[:, 1] - sl[:, 0]).numpy()
        print(f"  [fold {k+1}/5] tr={len(tr_idx)} (pos={int(y_np[tr_idx].sum())}, neg={int((y_np[tr_idx]==0).sum())}) va={len(va_idx)}", flush=True)

    platt_v7c = fit_balanced_platt(d_v7c[sel_idx], y_np[sel_idx])
    platt_sem = fit_balanced_platt(d_sem[sel_idx], y_np[sel_idx])

    sig_vec = np.vectorize(_sigmoid)
    p_v5b_ref = sig_vec(d_v5b_ref).astype(np.float32)
    p_v7a = sig_vec(d_v7a).astype(np.float32)
    p_v7b = sig_vec(d_v7b).astype(np.float32)
    p_v7c_c0 = sig_vec(d_v7c).astype(np.float32)
    p_v7c_c1 = sig_vec(platt_v7c[0] * d_v7c + platt_v7c[1]).astype(np.float32)
    p_sem_c0 = sig_vec(d_sem).astype(np.float32)
    p_sem_c1 = sig_vec(platt_sem[0] * d_sem + platt_sem[1]).astype(np.float32)
    p_joint_c0 = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_v7c_c0, p_sem_c0)], dtype=np.float32)
    p_joint_c1 = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_v7c_c1, p_sem_c1)], dtype=np.float32)

    cv_q95 = CrossVerifyPolicy(
        anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
        normal_damping=0.55, passive_guard=True, semantic_person_fallback=True,
    )
    p_v7c_c1_cv = np.array([
        cross_verify_motion(float(p), float(sa), yellow=0.60, low_motion=bool(lm), cv=cv_q95)["effective_risk"]
        for p, sa, lm in zip(p_v7c_c1, anom_q95_oof, low_m_oof)
    ], dtype=np.float32)
    p_joint_c1_cv = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_v7c_c1_cv, p_sem_c1)], dtype=np.float32)

    model_scores = {
        "V5b_ref_r1r4": p_v5b_ref,
        "V7a_scratch_1seed": p_v7a,
        "V7b_scratch_3seed": p_v7b,
        "V7c_ssl_3seed_C0": p_v7c_c0,
        "V7c_ssl_3seed_C1": p_v7c_c1,
        "V7_semantic_C0": p_sem_c0,
        "V7_semantic_C1": p_sem_c1,
        "V7_joint_70_30_C0": p_joint_c0,
        "V7_joint_70_30_C1": p_joint_c1,
        "V7_joint_70_30_C1_q95cv": p_joint_c1_cv,
    }
    bal_groups = [groups_all[i] for i in sel_idx]
    oof_balanced = {k: binary_metrics(y_np[sel_idx], s[sel_idx]) for k, s in model_scores.items()}
    oof_full = {k: binary_metrics(y_np, s) for k, s in model_scores.items()}
    oof_group_macro = {k: group_macro_metrics(y_np, s, groups_all, thr=0.50) for k, s in model_scores.items()}

    is_r6 = np.array([g.startswith("user_drowning:") for g in groups_all])
    is_surf = np.array([v == "surface" for v in views_all])
    subsets = {"R1_R5_all": ~is_r6, "R6_real_drowning_all": is_r6, "surface_all": is_surf, "aerial_all": ~is_surf}
    oof_subsets = {
        sname: {
            k: binary_metrics(y_np[mask], s[mask])
            for k, s in (("V5b_ref_r1r4", p_v5b_ref), ("V7c_ssl_3seed_C1", p_v7c_c1), ("V7_semantic_C1", p_sem_c1), ("V7_joint_70_30_C1", p_joint_c1))
        }
        for sname, mask in subsets.items()
    }

    boot_ci = {
        "V7c_ssl_3seed_C0": paired_group_bootstrap_ci(y_np[sel_idx], p_v7c_c0[sel_idx], None, bal_groups),
        "V7_joint_70_30_C1": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_c1[sel_idx], None, bal_groups),
        "delta_V7c_minus_V5b_ref": paired_group_bootstrap_ci(y_np[sel_idx], p_v7c_c0[sel_idx], p_v5b_ref[sel_idx], bal_groups),
        "delta_V7c_minus_V7b_scratch": paired_group_bootstrap_ci(y_np[sel_idx], p_v7c_c0[sel_idx], p_v7b[sel_idx], bal_groups),
        "delta_V7_joint_minus_V7c": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_c1[sel_idx], p_v7c_c1[sel_idx], bal_groups),
    }

    # Re-score cached 23-segment regression using fixed OOF Platt
    m_orig = json.loads((OUT / "motion_v7.cache.json").read_text(encoding="utf-8"))["rows"]
    s_orig = json.loads((OUT / "semantic_v7.cache.json").read_text(encoding="utf-8"))["rows"]
    diff_m = check_parity(m_orig, recalibrate_evidence(m_orig, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True))
    diff_s = check_parity(s_orig, recalibrate_evidence(s_orig, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=False))
    m_c1 = recalibrate_evidence(m_orig, t_old=1.0, a_new=platt_v7c[0], b_new=platt_v7c[1], is_motion=True)
    s_c1 = recalibrate_evidence(s_orig, t_old=1.0, a_new=platt_sem[0], b_new=platt_sem[1], is_motion=False)
    manifest_rows = read_manifest(ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json", graded=True)
    labels = [
        dict(video_sha256=r["video_sha256"], start_frame=r.get("start_frame", 0), end_frame=r.get("end_frame"),
             events=r["events"], event_targets=r.get("event_targets", []), group=r["group"])
        for r in manifest_rows
    ]
    policy = DualPolicy()
    reg_results = {}
    for name, ms, ss, cv in (
        ("R1_v7_C0_no_cv", m_orig, s_orig, None),
        ("R2_v7_C0_q95_veto_fb", m_orig, s_orig, cv_q95),
        ("R3_v7_C1_no_cv", m_c1, s_c1, None),
        ("R4_v7_C1_q95_veto_fb", m_c1, s_c1, cv_q95),
    ):
        eval_rows = []
        quad_cnt = Counter()
        for a, b in zip(ms, ss, strict=True):
            meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
            meta["motion_result"] = decide(associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
            meta["semantic_result"] = decide(associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy, semantic_internal=True, vessel_context=True)
            g_res = decide(associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
            if cv is not None:
                for o in g_res["observations"]:
                    quad_cnt[o.get("cv_quadrant", "none")] += 1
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
        }

    # Update experiment_report.json cleanly
    rep = json.loads((OUT / "experiment_report.json").read_text(encoding="utf-8"))
    rep["schema_version"] = "dual_v7_report_v2_refolded"
    rep["generated_at"] = datetime.now(timezone.utc).isoformat()
    rep["refold_note"] = "Recomputed 5-fold OOF on balanced pos/neg folds (pos=80/80/80/80/79, neg=89/88/88/88/89); full-841 checkpoints unchanged."
    rep["parity_max_abs_diff"] = {"motion_v7": diff_m, "semantic_v7": diff_s}
    rep["splits_summary"]["max_train_group_share"] = splits["five_fold_balance_capped"]["max_train_group_share"]
    rep["splits_summary"]["per_fold_capped"] = splits["five_fold_balance_capped"]["per_fold"]
    rep["calibrations_oof_only"] = {"V7c_platt": list(platt_v7c), "semantic_platt": list(platt_sem)}
    rep["oof_balanced_841"] = oof_balanced
    rep["oof_full_1292"] = oof_full
    rep["oof_group_macro"] = oof_group_macro
    rep["oof_subsets"] = oof_subsets
    rep["bootstrap_ci_95_balanced_841"] = boot_ci
    rep["regression_23seg_v7"] = reg_results
    rep["runtime"]["refold_seconds"] = round(time.monotonic() - t0, 2)
    (OUT / "experiment_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== FIXED BALANCED-841 OOF SUMMARY ===")
    for k, m in oof_balanced.items():
        t50 = m["thr_50"]
        gm = oof_group_macro[k]
        print(f"{k:26s} | AUC={m['roc_auc']:.4f} | BalAcc@0.5={t50['balanced_accuracy']*100:5.2f}% Rec={t50['recall']*100:5.2f}% F1={t50['f1']:.4f} | grpMacro={gm['group_macro_bal_acc']*100:5.2f}%", flush=True)
    print("\n=== BOOTSTRAP 95% CI ===")
    print(json.dumps(boot_ci, indent=2), flush=True)
    print("\n=== 23-SEGMENT REGRESSION SUMMARY ===")
    for k, r in reg_results.items():
        g = r["graded"]
        print(f"{k:28s} | Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | R {g['red']['hits']}/9 FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m)")


if __name__ == "__main__":
    main()
