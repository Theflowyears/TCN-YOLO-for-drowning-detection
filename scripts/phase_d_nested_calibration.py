"""Phase D1: Nested per-fold Platt calibration audit & Joint-vs-Semantic / Vanilla-TCN paired group-bootstrap CIs.

Reads strictly frozen V10 OOF fold_0..4 checkpoints and Phase 2 SOTA report (read-only).
Writes: outputs/experiments/dual_v10/phase_d/nested_calib_and_ci_report.json
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import fuse
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from scripts.tim_phase4_metrology_and_cascade import _calibration_metrics
from scripts.v10_train_and_ablate import infer_water_condition_v10
from scripts.v4_oof_calibration_and_ablation import _sigmoid
from scripts.v4_train_and_eval_cross_verify import SUP, binary_metrics
from scripts.v9_train_and_ablate import fit_continuous_platt, water_adaptive_tcn_weight

V10 = ROOT / "outputs/experiments/dual_v10"
OOF_FOLDS = V10 / "oof_folds"
OUT_DIR = V10 / "phase_d"
OUT_JSON = OUT_DIR / "nested_calib_and_ci_report.json"


def _roc_auc_score_np(y: np.ndarray, p: np.ndarray) -> float:
    return float(binary_metrics(y, p)["roc_auc"])


def _bootstrap_delta_auc(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, groups: list[str], n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    g_idx = {g: np.where(np.array(groups) == g)[0] for g in uniq}
    diffs = []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g_idx[g] for g in draw])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        diffs.append(_roc_auc_score_np(yy, p_a[idx]) - _roc_auc_score_np(yy, p_b[idx]))
    arr = np.asarray(diffs, dtype=np.float64)
    point = _roc_auc_score_np(y, p_a) - _roc_auc_score_np(y, p_b)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return {
        "n_samples": int(len(y)),
        "n_groups": int(len(uniq)),
        "point_delta": round(point, 4),
        "boot_mean": round(float(arr.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "valid_draws": int(len(arr)),
        "significant_nonzero": bool(lo > 0 or hi < 0),
    }


def _nested_platt(logits: np.ndarray, y: np.ndarray, folds: np.ndarray, *, a_lo: float, a_hi: float = 2.5, reg: float = 0.05) -> tuple[np.ndarray, list[list[float]]]:
    sig_v = np.vectorize(_sigmoid)
    p_out = np.zeros_like(logits, dtype=np.float32)
    params = []
    for k in range(5):
        tr = folds != k
        va = folds == k
        a, b = fit_continuous_platt(logits[tr], y[tr], a_lo=a_lo, a_hi=a_hi, reg=reg)
        params.append([round(float(a), 5), round(float(b), 5)])
        p_out[va] = sig_v(a * logits[va] + b).astype(np.float32)
    return p_out, params


def _eval_pack(y: np.ndarray, p: np.ndarray) -> dict:
    bm = binary_metrics(y, p)
    t50 = bm.get("thr_50", bm)
    cm = _calibration_metrics(y, p, n_bins=10)
    return {
        "roc_auc": bm["roc_auc"],
        "bal_acc": t50["balanced_accuracy"],
        "f1": t50["f1"],
        "fpr": t50["fpr"],
        "ece": cm["ece"],
        "brier": cm["brier"],
        "nll": cm["nll"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    oof_rep = json.loads((V10 / "oof_report.json").read_text(encoding="utf-8"))
    platt_tcn_g = tuple(oof_rep["calibrations_continuous_oof"]["V10_TCN_platt"])
    platt_sem_g = tuple(oof_rep["calibrations_continuous_oof"]["V10_Semantic_platt"])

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

    sig_v = np.vectorize(_sigmoid)
    y_sel = y_all[sel_idx]
    f_sel = folds_all[sel_idx]
    g_sel = [groups_all[i] for i in sel_idx]
    dt_sel = d_tcn[sel_idx]
    ds_sel = d_sem[sel_idx]
    w_all = water_adaptive_tcn_weight(x_all.numpy())
    w_sel = w_all[sel_idx]

    pt_raw_sel = sig_v(dt_sel).astype(np.float32)
    ps_raw_sel = sig_v(ds_sel).astype(np.float32)
    pt_glob_sel = sig_v(platt_tcn_g[0] * dt_sel + platt_tcn_g[1]).astype(np.float32)
    ps_glob_sel = sig_v(platt_sem_g[0] * ds_sel + platt_sem_g[1]).astype(np.float32)

    pt_n75, pt_n75_p = _nested_platt(dt_sel, y_sel, f_sel, a_lo=0.75)
    ps_n75, ps_n75_p = _nested_platt(ds_sel, y_sel, f_sel, a_lo=0.75)
    pt_n20, pt_n20_p = _nested_platt(dt_sel, y_sel, f_sel, a_lo=0.20)
    ps_n20, ps_n20_p = _nested_platt(ds_sel, y_sel, f_sel, a_lo=0.20)

    pj_glob = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(pt_glob_sel, ps_glob_sel, w_sel)], dtype=np.float32)
    pj_n75 = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(pt_n75, ps_n75, w_sel)], dtype=np.float32)
    pj_n20 = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(pt_n20, ps_n20, w_sel)], dtype=np.float32)

    # Full-set global calibrated for water-condition bootstrap
    pt_glob_all = sig_v(platt_tcn_g[0] * d_tcn + platt_tcn_g[1]).astype(np.float32)
    ps_glob_all = sig_v(platt_sem_g[0] * d_sem + platt_sem_g[1]).astype(np.float32)
    pj_glob_all = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(pt_glob_all, ps_glob_all, w_all)], dtype=np.float32)

    ci_joint_vs_sem_bal = _bootstrap_delta_auc(y_sel, pj_glob, ps_glob_sel, g_sel)
    ci_joint_vs_sem_water = {}
    for wc in sorted(set(water_all)):
        idx = np.where(np.array(water_all) == wc)[0]
        g_wc = [groups_all[i] for i in idx]
        ci_joint_vs_sem_water[wc] = _bootstrap_delta_auc(y_all[idx], pj_glob_all[idx], ps_glob_all[idx], g_wc)

    report = {
        "schema_version": "phase_d_nested_calibration_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "balanced_n": int(len(sel_idx)),
        "tcn": {
            "raw": _eval_pack(y_sel, pt_raw_sel),
            "global_platt_alo075": {**_eval_pack(y_sel, pt_glob_sel), "params": [round(float(x), 5) for x in platt_tcn_g]},
            "nested_platt_alo075": {**_eval_pack(y_sel, pt_n75), "fold_params": pt_n75_p},
            "nested_platt_alo020": {**_eval_pack(y_sel, pt_n20), "fold_params": pt_n20_p},
        },
        "semantic": {
            "raw": _eval_pack(y_sel, ps_raw_sel),
            "global_platt_alo075": {**_eval_pack(y_sel, ps_glob_sel), "params": [round(float(x), 5) for x in platt_sem_g]},
            "nested_platt_alo075": {**_eval_pack(y_sel, ps_n75), "fold_params": ps_n75_p},
            "nested_platt_alo020": {**_eval_pack(y_sel, ps_n20), "fold_params": ps_n20_p},
        },
        "joint_adaptive": {
            "global_platt_alo075": _eval_pack(y_sel, pj_glob),
            "nested_platt_alo075": _eval_pack(y_sel, pj_n75),
            "nested_platt_alo020": _eval_pack(y_sel, pj_n20),
        },
        "bootstrap_joint_adaptive_minus_semantic_cal_2000": {
            "balanced_1208": ci_joint_vs_sem_bal,
            "by_water_condition": ci_joint_vs_sem_water,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("TCN  global(0.75) ECE={:.5f} Brier={:.5f} | nested(0.75) ECE={:.5f} Brier={:.5f} | nested(0.20) ECE={:.5f} Brier={:.5f}".format(
        report["tcn"]["global_platt_alo075"]["ece"], report["tcn"]["global_platt_alo075"]["brier"],
        report["tcn"]["nested_platt_alo075"]["ece"], report["tcn"]["nested_platt_alo075"]["brier"],
        report["tcn"]["nested_platt_alo020"]["ece"], report["tcn"]["nested_platt_alo020"]["brier"],
    ))
    print("SEM  global(0.75) ECE={:.5f} Brier={:.5f} | nested(0.75) ECE={:.5f} Brier={:.5f} | nested(0.20) ECE={:.5f} Brier={:.5f}".format(
        report["semantic"]["global_platt_alo075"]["ece"], report["semantic"]["global_platt_alo075"]["brier"],
        report["semantic"]["nested_platt_alo075"]["ece"], report["semantic"]["nested_platt_alo075"]["brier"],
        report["semantic"]["nested_platt_alo020"]["ece"], report["semantic"]["nested_platt_alo020"]["brier"],
    ))
    print("JNT  global(0.75) ECE={:.5f} Brier={:.5f} | nested(0.75) ECE={:.5f} Brier={:.5f} | nested(0.20) ECE={:.5f} Brier={:.5f}".format(
        report["joint_adaptive"]["global_platt_alo075"]["ece"], report["joint_adaptive"]["global_platt_alo075"]["brier"],
        report["joint_adaptive"]["nested_platt_alo075"]["ece"], report["joint_adaptive"]["nested_platt_alo075"]["brier"],
        report["joint_adaptive"]["nested_platt_alo020"]["ece"], report["joint_adaptive"]["nested_platt_alo020"]["brier"],
    ))
    print("Boot Joint-Sem Balanced-1208:", ci_joint_vs_sem_bal)
    for wc, ci in ci_joint_vs_sem_water.items():
        print(f"Boot Joint-Sem {wc}:", ci)


if __name__ == "__main__":
    main()
