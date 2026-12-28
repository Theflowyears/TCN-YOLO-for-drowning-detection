"""V11 Batch 2 Stage 1: OOF ablation of #1 physics aug, #7 normality holdout,
#13 logit damping, #6 aerial adaptation. Zero video re-extraction.

Writes ONLY under outputs/experiments/dual_v11/ (batch2_oof_report.json +
batch2_oof_folds/fold_k checkpoints reusable by Stage 2).
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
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

from drone_rescue.inference.dual import CrossVerifyPolicy, cross_verify_motion, fuse
from drone_rescue.temporal.normality import (
    NormalSwimAnomalyModel, load_normality_checkpoint, save_normality_checkpoint,
)
from drone_rescue.temporal.tcn import MotionEnsemble, load_tcn_checkpoint
from drone_rescue.training.group_balance import compute_group_weights
from scripts.historical_holdouts import protection
from scripts.train_video_clip_head import load_blocked_groups
from scripts.v10_train_and_ablate import infer_water_condition_v10
from scripts.v11_batch1_eval import _boot_pair, V10, V11, OOF_FOLDS, CACHE_DIR
from scripts.v4_oof_calibration_and_ablation import _sigmoid, compact_branch, recalibrate_evidence
from scripts.v4_train_and_eval_cross_verify import (
    CAT, SUP, binary_metrics, build_purified_normal_manifold, read_jsonl,
)
from scripts.v5_ssl_pretrain_and_ensemble import SEEDS
from scripts.v8_multi_water_retrain import save_v8_ensemble, train_v8_member
from scripts.v9_train_and_ablate import fit_continuous_platt, water_adaptive_tcn_weight
from scripts.tim_phase4_metrology_and_cascade import _calibration_metrics

B2_FOLDS = V11 / "batch2_oof_folds"
_sig = np.vectorize(_sigmoid)

KW_V10 = dict(a_lo=0.75, a_hi=2.5, class_balanced=True, prior_correct=False)
KW_A020 = dict(a_lo=0.20, a_hi=2.5, class_balanced=True, prior_correct=True)


def _auc_np(y, p):
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    # tie-average ranks
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    r_pos = ranks[y == 1].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _boot_auc(y, p_base, p_new, groups, n_boot=2000, seed=42, chunk=50):
    """Vectorized paired group bootstrap for AUROC delta (new - base, >0 improvement).

    Rank-sum AUC computed on gathered resample matrices in chunks; ties get
    average ranks via lexsort on (value, position).
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    pb = np.asarray(p_base, dtype=np.float64)
    pn = np.asarray(p_new, dtype=np.float64)
    uniq = sorted(set(groups.tolist()))
    G = len(uniq)
    gid = np.searchsorted(np.array(uniq), groups)
    order_g = np.argsort(gid, kind="stable")
    bounds = np.searchsorted(gid[order_g], np.arange(G + 1))
    starts, lens = bounds[:-1], np.diff(bounds)
    max_len = int(lens.max())
    pos_in_g = np.arange(len(y)) - starts[gid[order_g]]
    # index matrix [G, max_len]; padded entries point to row 0 with weight 0
    idx_mat = np.zeros((G, max_len), dtype=np.int64)
    w_mat = np.zeros((G, max_len), dtype=np.float64)
    idx_mat[gid[order_g], pos_in_g] = pos_in_g
    w_mat[gid[order_g], pos_in_g] = 1.0
    # build per-group y/weights directly from sorted arrays
    y_sorted = y[order_g]
    y_mat = np.zeros((G, max_len), dtype=np.float64)
    y_mat[gid[order_g], pos_in_g] = y_sorted
    npos_g = (y_mat * w_mat).sum(axis=1)
    nneg_g = w_mat.sum(axis=1) - npos_g
    rng = np.random.default_rng(seed)
    deltas = []
    for s0 in range(0, n_boot, chunk):
        b = min(chunk, n_boot - s0)
        picks = rng.integers(0, G, size=(b, G))
        pos = idx_mat[picks]                     # [b, G, max_len] positions within group
        w = w_mat[picks]
        yy = y_mat[picks]
        npos = npos_g[picks].sum(axis=1)         # [b]
        nneg = nneg_g[picks].sum(axis=1)
        valid = (npos > 0) & (nneg > 0)
        if not valid.any():
            continue
        pos = pos[valid]; w = w[valid]; yy = yy[valid]
        pk = picks[valid]
        npos = npos[valid]; nneg = nneg[valid]
        bb, g, t = pos.shape
        # gather global sample indices: group start + within-group position
        gstart = starts[pk]                      # [bb, G]
        gidx = gstart[:, :, None] + pos          # [bb, G, t] index into sorted arrays
        mask2 = (w.reshape(bb, g * t) > 0)
        pos2 = (yy.reshape(bb, g * t) > 0) & mask2
        out_b = np.empty(bb); out_n = np.empty(bb)
        for src, out in ((pb, out_b), (pn, out_n)):
            vals = src[order_g][gidx].reshape(bb, g * t)
            # invalid/pad entries sort last with value +inf
            vals = np.where(mask2, vals, np.inf)
            order = np.argsort(vals, axis=1, kind="stable")
            ranks = np.empty_like(order, dtype=np.float64)
            np.put_along_axis(ranks, order, np.broadcast_to(np.arange(1, g * t + 1, dtype=np.float64), (bb, g * t)), axis=1)
            sv = np.take_along_axis(vals, order, axis=1)
            # tie-average: group boundaries where value changes
            newgrp = np.ones_like(sv, dtype=bool)
            newgrp[:, 1:] = sv[:, 1:] != sv[:, :-1]
            grp_id = np.cumsum(newgrp, axis=1) - 1
            grp_id[:, 0] = 0
            ngrp = int(grp_id.max()) + 1
            # sum & count per tie group per row (ranks in SORTED order = position+1)
            flat_id = grp_id + (np.arange(bb)[:, None] * ngrp)
            sorted_ranks = np.broadcast_to(np.arange(1, g * t + 1, dtype=np.float64), (bb, g * t))
            sums = np.bincount(flat_id.ravel(), weights=sorted_ranks.ravel(), minlength=bb * ngrp).reshape(bb, ngrp)
            cnts = np.bincount(flat_id.ravel(), minlength=bb * ngrp).reshape(bb, ngrp)
            avg = sums / np.maximum(cnts, 1)
            ranks_avg = np.take_along_axis(avg, grp_id, axis=1)
            ranks_orig = np.empty_like(ranks_avg)
            np.put_along_axis(ranks_orig, order, ranks_avg, axis=1)
            rpos = (ranks_orig * pos2).sum(axis=1)
            out[:] = (rpos - npos * (npos + 1) / 2.0) / (npos * nneg)
        deltas.append(out_n - out_b)
    if not deltas:
        return {"point_delta": 0.0, "ci95": [0.0, 0.0], "verdict": "not_proven", "valid_draws": 0}
    arr = np.concatenate(deltas)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    point = _auc_np(y, pn) - _auc_np(y, pb)
    return {"point_delta": round(float(point), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "verdict": "improvement" if lo > 0 else "regression" if hi < 0 else "not_proven",
            "valid_draws": int(len(arr))}


def _nested_platt(dt, ds, y, folds, is_pool, *, hybrid=False):
    """Per-fold Platt on f!=k; returns nested cal arrays + params + full params."""
    pt = np.zeros_like(dt)
    ps = np.zeros_like(ds)
    params_t, params_s = [], []
    for k in range(5):
        tr = folds != k
        va = folds == k
        kw_tr = KW_V10
        at, bt = fit_continuous_platt(dt[tr], y[tr], **kw_tr)
        as_, bs = fit_continuous_platt(ds[tr], y[tr], **kw_tr)
        params_t.append([at, bt])
        params_s.append([as_, bs])
        pt[va] = _sig(at * dt[va] + bt).astype(np.float32)
        ps[va] = _sig(as_ * ds[va] + bs).astype(np.float32)
        if hybrid:
            at2, bt2 = fit_continuous_platt(dt[tr], y[tr], **KW_A020)
            as2, bs2 = fit_continuous_platt(ds[tr], y[tr], **KW_A020)
            pool_va = va & is_pool
            nonpool_va = va & ~is_pool
            pt[pool_va] = _sig(at * dt[pool_va] + bt).astype(np.float32)
            ps[pool_va] = _sig(as_ * ds[pool_va] + bs).astype(np.float32)
            pt[nonpool_va] = _sig(at2 * dt[nonpool_va] + bt2).astype(np.float32)
            ps[nonpool_va] = _sig(as2 * ds[nonpool_va] + bs2).astype(np.float32)
    return pt, ps, {"tcn": params_t, "sem": params_s}


def _metrics(y, p):
    bm = binary_metrics(y, p)
    t50 = bm.get("thr_50", bm)
    cm = _calibration_metrics(y, p)
    return {"roc_auc": bm["roc_auc"], "bal_acc": t50["balanced_accuracy"], "f1": t50["f1"],
            "fpr": t50["fpr"], "ece": cm["ece"], "brier": cm["brier"], "nll": cm["nll"]}
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", help="auto|cuda:0|cpu")
    args = parser.parse_args()
    t0 = time.monotonic()
    V11.mkdir(parents=True, exist_ok=True)
    B2_FOLDS.mkdir(parents=True, exist_ok=True)
    if args.device != "auto":
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[B2 S1] device={device}", flush=True)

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
    x_sem_all = sem_data["X"].float()
    groups_all = [str(g) for g in tcn_data["groups"]]
    views_all = [str(v) for v in tcn_data["views"]]
    water_all = [infer_water_condition_v10(g, v) for g, v in zip(groups_all, views_all)]
    y_np = y_all.numpy()
    n = len(y_np)
    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    folds_all = np.array([int(splits["fold_of_group"][g]) for g in groups_all], dtype=np.int64)
    y_sel = y_np[sel_idx]
    f_sel = folds_all[sel_idx]
    g_sel = [groups_all[i] for i in sel_idx]
    w_sel = [water_all[i] for i in sel_idx]
    is_pool_sel = np.array([w == "pool_indoor" for w in w_sel])
    w_tcn_sel = water_adaptive_tcn_weight(x_all.numpy())[sel_idx]
    r8_sel = np.array([g.startswith("user_normal_r8:") for g in g_sel])
    r78_sel = np.array([g.startswith(("user_batch_r7:", "user_normal_r8:")) for g in g_sel])

    # --- frozen V10 OOF logits (B0 reference) + semantic reuse ---
    d_tcn_v10 = np.zeros(n, dtype=np.float32)
    d_sem = np.zeros(n, dtype=np.float32)
    anom_v10 = np.zeros(n, dtype=np.float32)
    lowm_v10 = np.zeros(n, dtype=bool)
    cond_v10 = []
    for k in range(5):
        va = np.where(folds_all == k)[0]
        fdir = OOF_FOLDS / f"fold_{k}"
        t_mod, _ = load_tcn_checkpoint(fdir / "motion_tcn_surface.pth", device=device)
        s_mod, _ = load_tcn_checkpoint(fdir / "semantic.pth", device=device)
        n_mod, n_ckpt = load_normality_checkpoint(fdir / "normality.pth", device=device)
        cond_v10.append(float(torch.linalg.cond(torch.linalg.inv(n_mod.latent_prec)).item()))
        with torch.no_grad():
            wl, _ = t_mod(x_all[va].to(device), m_all[va].to(device))
            d_tcn_v10[va] = (wl[:, 1] - wl[:, 0]).cpu().numpy()
            sl, _ = s_mod(x_sem_all[va].unsqueeze(1).to(device))
            d_sem[va] = (sl[:, 1] - sl[:, 0]).cpu().numpy()
            sc = n_mod.score(x_all[va].to(device), m_all[va].to(device))
            anom_v10[va] = sc["anomaly"].cpu().numpy()
            lowm_v10[va] = sc["low_motion"].cpu().numpy()
    auc_t_v10 = _auc_np(y_sel, _sig(d_tcn_v10[sel_idx]))
    auc_s_v10 = _auc_np(y_sel, _sig(d_sem[sel_idx]))
    assert abs(auc_t_v10 - 0.7821) < 1e-3 and abs(auc_s_v10 - 0.9004) < 1e-3, (
        f"B0 parity failed: tcn={auc_t_v10}, sem={auc_s_v10}")
    print(f"[B2 S1] B0 parity OK: tcn={auc_t_v10:.4f} sem={auc_s_v10:.4f}", flush=True)

    # --- B1: physics-aug TCN retrain (5 folds x 3 seeds); B5b: aerial 2x upweight ---
    d_tcn_b1 = np.zeros(n, dtype=np.float32)
    d_tcn_b5b = np.zeros(n, dtype=np.float32)
    d_tcn_b5a = np.zeros(n, dtype=np.float32)  # aerial-routed variant of B1
    anom_b2 = np.zeros(n, dtype=np.float32)
    lowm_b2 = np.zeros(n, dtype=bool)
    norm_stats_b2 = []
    for k in range(5):
        tk = time.monotonic()
        va_idx = np.where(folds_all == k)[0]
        tr_idx = np.array([i for i in sel_idx if folds_all[i] != k], dtype=np.int64)
        va_groups = {groups_all[i] for i in va_idx}
        tr_groups = [groups_all[i] for i in tr_idx]
        tr_sw_np = np.array(compute_group_weights(tr_groups, mode="inv_sqrt", max_weight=4.0), dtype=np.float32)
        tr_sw = torch.from_numpy(tr_sw_np)
        tr_aerial = np.array([water_all[i] == "aerial_sea" for i in tr_idx])
        b2dir = B2_FOLDS / f"fold_{k}"
        b2dir.mkdir(parents=True, exist_ok=True)

        members_b1 = []
        for sd in SEEDS:
            mt = train_v8_member(
                x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                hidden_dim=64, layers=3, dilations=(1, 2, 4), ssl_ckpt=None, seed=sd + k,
                device=device, physics_aug=True,
            )
            members_b1.append(mt)
        with torch.no_grad():
            lt = []
            for mt in members_b1:
                wl, _ = mt(x_all[va_idx].to(device), m_all[va_idx].to(device))
                lt.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_tcn_b1[va_idx] = np.mean(lt, axis=0)
        save_v8_ensemble(members_b1, b2dir / "motion_tcn_surface.pth", branch="surface",
                         hidden_dim=64, layers=3, dilations=(1, 2, 4),
                         all_groups=sorted(set(tr_groups)), ssl_sha="")
        save_v8_ensemble(members_b1, b2dir / "motion_tcn_aerial.pth", branch="aerial",
                         hidden_dim=64, layers=3, dilations=(1, 2, 4),
                         all_groups=sorted(set(tr_groups)), ssl_sha="")

        # B5a: freeze encoder, fine-tune heads on aerial train windows with anchor L2
        aer_tr = tr_idx[tr_aerial]
        ft_members = []
        if len(aer_tr) >= 4:
            for mt in members_b1:
                fm = copy.deepcopy(mt)
                base_state = {n_: p.detach().clone() for n_, p in mt.named_parameters()}
                for n_, p in fm.named_parameters():
                    p.requires_grad_(n_.startswith(("mean_head.", "frame_skip.")))
                head_params = [p for n_, p in fm.named_parameters() if p.requires_grad]
                opt_h = torch.optim.AdamW(head_params, lr=5e-4, weight_decay=5e-2)
                xa = x_all[aer_tr].to(device)
                ma = m_all[aer_tr].to(device)
                ya = y_all[aer_tr].to(device)
                fa = f_all[aer_tr].to(device)
                fm.train()
                for _ in range(15):
                    opt_h.zero_grad(set_to_none=True)
                    wl, fl = fm(xa, ma)
                    loss = F.cross_entropy(wl, ya, label_smoothing=0.05)
                    tf = fa.masked_fill(~ma, -100)
                    loss = loss + 0.5 * F.cross_entropy(fl.reshape(-1, 2), tf.reshape(-1), ignore_index=-100)
                    anchor = sum(((p - base_state[n_].to(p.device)) ** 2).sum()
                                 for n_, p in fm.named_parameters() if p.requires_grad)
                    loss = loss + 0.1 * anchor
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head_params, 2.0)
                    opt_h.step()
                fm.eval()
                ft_members.append(fm)
            ens_ft = MotionEnsemble(ft_members)
            save_v8_ensemble(ft_members, b2dir / "motion_tcn_aerial_ft.pth", branch="aerial",
                             hidden_dim=64, layers=3, dilations=(1, 2, 4),
                             all_groups=sorted(set(tr_groups)), ssl_sha="")
            va_aer = np.array([i for i in va_idx if water_all[i] == "aerial_sea"], dtype=np.int64)
            with torch.no_grad():
                if len(va_aer):
                    wl, _ = ens_ft(x_all[va_aer].to(device), m_all[va_aer].to(device))
                    d_tcn_b5a[va_aer] = (wl[:, 1] - wl[:, 0]).cpu().numpy()
        d_tcn_b5a[va_idx] = np.where(np.array([water_all[i] == "aerial_sea" for i in va_idx]),
                                    d_tcn_b5a[va_idx], d_tcn_b1[va_idx])

        # B5b: physics aug + 2x aerial sample weight
        sw_b5b = tr_sw_np.copy()
        sw_b5b[tr_aerial] *= 2.0
        lt = []
        for sd in SEEDS:
            mt = train_v8_member(
                x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], torch.from_numpy(sw_b5b),
                hidden_dim=64, layers=3, dilations=(1, 2, 4), ssl_ckpt=None, seed=sd + k,
                device=device, physics_aug=True,
            )
            with torch.no_grad():
                wl, _ = mt(x_all[va_idx].to(device), m_all[va_idx].to(device))
                lt.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_tcn_b5b[va_idx] = np.mean(lt, axis=0)

        # B2: normality holdout + relative ridge
        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in va_groups]
        man_groups_keep = [manifold["groups"][i] for i in man_keep]
        n_mod = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        st = n_mod.fit_normal_manifold(
            manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3, seed=42 + k, device=device,
            center_quantile=0.95, ridge=0.10, relative_ridge=True,
            groups=man_groups_keep, cal_holdout_frac=0.20,
        )
        norm_stats_b2.append({kk: st[kk] for kk in ("train_windows", "cal_windows", "cal_holdout_groups")}
                             | {"cov_cond": st["calibration"]["cov_cond"]})
        save_normality_checkpoint(n_mod, b2dir / "normality.pth", meta={
            "num_windows": len(man_keep), "center_quantile": 0.95, "relative_ridge": True,
            "cal_holdout_frac": 0.20, "fit_stats": st, "diagnostic_only": True,
        })
        with torch.no_grad():
            sc = n_mod.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
            anom_b2[va_idx] = sc["anomaly"].cpu().numpy()
            lowm_b2[va_idx] = sc["low_motion"].cpu().numpy()
        print(f"[B2 S1] fold {k} done in {time.monotonic()-tk:.1f}s "
              f"(aerial_tr={len(aer_tr)}, norm_cal_g={st['cal_holdout_groups']}, cond={st['calibration']['cov_cond']:.1f})", flush=True)
    # --- Arm assembly: TCN source x Normality source x CV mode ---
    cv_mult = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                                normal_damping=0.55, passive_guard=True, semantic_person_fallback=False)
    def cv_logit(pen):
        return CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                                 normal_damping=0.55, passive_guard=True, semantic_person_fallback=False,
                                 damping_mode="logit", normal_logit_penalty=pen, borderline_logit_penalty=0.35)

    arms_spec = {
        "B0_v10_ref":        dict(tcn=d_tcn_v10, anom=anom_v10, lowm=lowm_v10, cv=cv_mult, eps=1e-3),
        "B1_phys_aug":       dict(tcn=d_tcn_b1,  anom=anom_v10, lowm=lowm_v10, cv=cv_mult, eps=1e-3),
        "B2_norm_holdout":   dict(tcn=d_tcn_v10, anom=anom_b2,  lowm=lowm_b2,  cv=cv_mult, eps=1e-3),
        "B3_phys_plus_norm": dict(tcn=d_tcn_b1,  anom=anom_b2,  lowm=lowm_b2,  cv=cv_mult, eps=1e-3),
        "B4_logit_p10":      dict(tcn=d_tcn_b1,  anom=anom_b2,  lowm=lowm_b2,  cv=cv_logit(1.0), eps=1e-3),
        "B4_logit_p15":      dict(tcn=d_tcn_b1,  anom=anom_b2,  lowm=lowm_b2,  cv=cv_logit(1.5), eps=1e-3),
        "B4_logit_p20":      dict(tcn=d_tcn_b1,  anom=anom_b2,  lowm=lowm_b2,  cv=cv_logit(2.0), eps=1e-3),
        "B4_logit_p15_eps6": dict(tcn=d_tcn_b1,  anom=anom_b2,  lowm=lowm_b2,  cv=cv_logit(1.5), eps=1e-6),
        "B5a_aerial_ft":     dict(tcn=d_tcn_b5a, anom=anom_b2,  lowm=lowm_b2,  cv=cv_mult, eps=1e-3),
        "B5b_aerial_up2x":   dict(tcn=d_tcn_b5b, anom=anom_b2,  lowm=lowm_b2,  cv=cv_mult, eps=1e-3),
    }

    results = {}
    nested_dump = {}
    for arm, spec in arms_spec.items():
        dt = spec["tcn"][sel_idx]
        ds = d_sem[sel_idx]
        anom = spec["anom"][sel_idx]
        lowm = spec["lowm"][sel_idx]
        cv = spec["cv"]
        eps = spec["eps"]
        arm_res = {}
        for cal_name, hybrid in (("v10_balanced", False), ("pool_hybrid", True)):
            pt, ps, params = _nested_platt(dt, ds, y_sel, f_sel, is_pool_sel, hybrid=hybrid)
            nested_dump[f"{arm}|{cal_name}"] = params
            pcv = np.array([cross_verify_motion(float(p), float(sa), yellow=0.60, low_motion=bool(lm), cv=cv)["effective_risk"]
                            for p, sa, lm in zip(pt, anom, lowm)], dtype=np.float32)
            pj = np.array([fuse(float(a), float(b), float(w), eps=eps) for a, b, w in zip(pt, ps, w_tcn_sel)], dtype=np.float32)
            pjcv = np.array([fuse(float(a), float(b), float(w), eps=eps) for a, b, w in zip(pcv, ps, w_tcn_sel)], dtype=np.float32)
            branches = {"tcn": pt, "joint": pj, "joint_cv": pjcv}
            subsets = {"balanced_1208": np.ones(len(y_sel), dtype=bool)}
            for cond in sorted(set(w_sel)):
                subsets[cond] = np.array([w == cond for w in w_sel])
            subsets["r7_r8_hardneg"] = r78_sel
            cal_res = {}
            for sub, mask in subsets.items():
                yy = y_sel[mask]
                gg = [g for g, mm in zip(g_sel, mask) if mm]
                sub_res = {}
                for bname, pp in branches.items():
                    pm = pp[mask]
                    if yy.min() == yy.max():
                        sub_res[bname] = {"n": int(mask.sum()), "pos": int(yy.sum()),
                                          "mean_p": round(float(pm.mean()), 4),
                                          "fpr_50": round(float((pm >= 0.5).mean()), 4)}
                        continue
                    met = _metrics(yy, pm)
                    if arm != "B0_v10_ref" and len(yy) > 10:
                        b0 = results["B0_v10_ref"][cal_name][sub][bname]
                        met["vs_B0"] = _boot_pair(yy, b0["_p"], pm, gg)
                        met["auc_vs_B0"] = _boot_auc(yy, b0["_p"], pm, gg)
                    met["_p"] = pm
                    sub_res[bname] = met
                cal_res[sub] = sub_res
            arm_res[cal_name] = cal_res
        results[arm] = arm_res
        b = arm_res["v10_balanced"]["balanced_1208"]
        print(f"[B2 S1] {arm:20s} tcnAUC={b['tcn']['roc_auc']:.4f} jointAUC={b['joint']['roc_auc']:.4f} "
              f"jointcvAUC={b['joint_cv']['roc_auc']:.4f} jointECE={b['joint']['ece']:.4f}", flush=True)

    # --- Normality diagnostics ---
    def _norm_diag(anom_full, lowm_full):
        a = anom_full[sel_idx]
        lm = lowm_full[sel_idx]
        active = ~lm
        yy = y_sel[active]
        auc_active = _auc_np(yy, a[active]) if yy.min() != yy.max() else None
        neg = y_sel == 0
        r8neg = neg & r8_sel
        return {
            "active_anomaly_auc": round(auc_active, 4) if auc_active is not None else None,
            "neg_anomaly_mean": round(float(a[neg].mean()), 4),
            "neg_anomaly_q90": round(float(np.quantile(a[neg], 0.90)), 4),
            "r8neg_anomaly_mean": round(float(a[r8neg].mean()), 4) if r8neg.any() else None,
            "r8neg_anomaly_q90": round(float(np.quantile(a[r8neg], 0.90)), 4) if r8neg.any() else None,
            "pos_anomaly_mean": round(float(a[~neg].mean()), 4),
        }
    norm_diag = {
        "v10": _norm_diag(anom_v10, lowm_v10) | {"cov_cond_mean": round(float(np.mean(cond_v10)), 1)},
        "b2_holdout_relridge": _norm_diag(anom_b2, lowm_b2) | {
            "cov_cond_mean": round(float(np.mean([s["cov_cond"] for s in norm_stats_b2])), 1),
            "per_fold": norm_stats_b2},
    }

    # --- 23-seg maritime #13 decision replay (frozen caches, full-fit v10 Platt) ---
    from scripts.v11_operating_point_eval import _eval_23seg_op
    from drone_rescue.inference.dual import DualPolicy, associate, decide
    from drone_rescue.inference.submersion import SubmersionPolicy
    from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
    man23 = json.loads((ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json").read_text(encoding="utf-8"))
    s23 = json.loads((V10 / "semantic_v10.cache.json").read_text(encoding="utf-8"))["rows"]
    m23_raw = json.loads((V10 / "motion_v10_wiseft_newrev.cache.json").read_text(encoding="utf-8"))["rows"]
    labels23 = []
    for m, r in zip(man23, m23_raw, strict=True):
        assert m.get("start_frame", 0) == r["start_frame"] and m.get("end_frame") == r["end_frame"]
        labels23.append(dict(video_sha256=r["video_sha256"], start_frame=r["start_frame"], end_frame=r["end_frame"],
                             events=m["events"], event_targets=m.get("event_targets", []), group=m["group"]))
    m23_wf = enrich_evidence_with_confinement(m23_raw)
    sp_policy = SubmersionPolicy()
    mar23 = {"baseline_mult": _eval_23seg_op(m23_wf, s23, labels23, DualPolicy(), {}, cv=cv_mult, sp=sp_policy)}
    for pen in (1.0, 1.5, 2.0):
        mar23[f"logit_p{int(pen*10)}"] = _eval_23seg_op(m23_wf, s23, labels23, DualPolicy(), {}, cv=cv_logit(pen), sp=sp_policy)
    g0 = mar23["baseline_mult"]["graded"]
    assert (g0["yellow"]["hits"], g0["yellow"]["false_alerts"], g0["red"]["hits"]) == (4, 100, 0), "23seg parity failed"
    print("[B2 S1] maritime replay done, parity OK", flush=True)

    # strip raw probability arrays before dump
    def _strip(obj):
        if isinstance(obj, dict):
            return {k: _strip(v) for k, v in obj.items() if k != "_p"}
        return obj
    report = {
        "schema_version": "dual_v11_batch2_stage1_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.monotonic() - t0, 2),
        "b0_parity": {"tcn_auc": auc_t_v10, "sem_auc": auc_s_v10},
        "normality_diagnostics": norm_diag,
        "arms": _strip(results),
        "nested_platt_params": nested_dump,
        "maritime_23seg_cv_replay": mar23,
    }
    out_p = V11 / "batch2_oof_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[B2 S1] Completed in {report['runtime_seconds']}s. Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()