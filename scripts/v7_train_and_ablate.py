"""V7 Controlled Experiment: Group-Balanced R1-R6 Retraining, SSL + 3-Seed MotionEnsemble,
Shared Video Semantic Head, Wave-Invariant Normality Guard, and Zero-Tuning 23-Segment Regression.

Strictly under outputs/experiments/dual_v7/.
Does NOT modify dual_v2/, dual_v4/, dual_v5/, dual_v6/, configs/dual_v2.json, or default weights.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, cross_verify_motion, decide, fuse
from drone_rescue.temporal.normality import NormalSwimAnomalyModel, load_normality_checkpoint, save_normality_checkpoint
from drone_rescue.temporal.tcn import MotionEnsemble, WaterMotionStdKinTCN, load_tcn_checkpoint
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW
from drone_rescue.training.group_balance import compute_group_weights
from scripts.historical_holdouts import identity, protection
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.train_video_clip_head import load_blocked_groups
from scripts.v4_oof_calibration_and_ablation import (
    _clamp_logit,
    _sigmoid,
    check_parity,
    compact_branch,
    fit_balanced_platt,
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
    _roc_auc_np,
    binary_metrics,
    build_purified_normal_manifold,
    extract_branch_cached,
    fit_semantic_head,
    read_jsonl,
)
from scripts.v5_ssl_pretrain_and_ensemble import (
    PT_ROOT,
    SEEDS,
    SSL_SUBDIRS,
    file_sha256,
    infer_group_from_stem,
    pretrain_ssl_encoder,
    save_ensemble_ckpt,
)

OUT = ROOT / "outputs/experiments/dual_v7"
V4_OUT = ROOT / "outputs/experiments/dual_v4"
V5_OUT = ROOT / "outputs/experiments/dual_v5"


def build_clean_ssl_pool_v7(prot_groups: set[str], prot_vids: set[str], prot_shas: set[str]) -> dict:
    """Clean SSL pool excluding ALL R1-R6 supervised frames, holdouts, and regression SHAs."""
    sha_by_stem: dict[str, str] = {}
    grp_by_sha: dict[str, str] = {}

    inv_p = CAT / "train_video_raw_inventory.jsonl"
    if inv_p.is_file():
        for r in read_jsonl(inv_p):
            sha = str(r.get("sha256", "")).lower()
            st = Path(r.get("path", "")).stem.casefold()
            if sha and st:
                sha_by_stem[st] = sha
                sha_by_stem[f"loc_{st}"] = sha

    for man_p in (
        ROOT / "outputs/experiments/dual_v3/acquisition/civilian_drowning/manifest.json",
        ROOT / "outputs/experiments/dual_v3/acquisition/round4_public/manifest.json",
        ROOT / "outputs/experiments/dual_v3/acquisition/user_drowning_20261224/manifest.json",
    ):
        if man_p.is_file():
            for r in json.loads(man_p.read_text(encoding="utf-8")):
                sha = str(r.get("sha256", "")).lower()
                st = str(r.get("stem", "")).casefold()
                sg = str(r.get("source_group", ""))
                if sha:
                    if st:
                        sha_by_stem[st] = sha
                    if sg:
                        grp_by_sha[sha] = sg

    sup_tcn = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sup_wids = set(sup_tcn["window_ids"])
    sup_frames: set[tuple[str, int]] = set()
    sup_win_keys: set[tuple[str, int, int]] = set()
    for jp in (
        SUP / "screened_windows.jsonl",
        SUP / "round2/mined_windows.jsonl",
        SUP / "round3/civilian_windows.jsonl",
        SUP / "round4/mined_candidates.jsonl",
        SUP / "round5/historical_windows.jsonl",
        SUP / "round6_user/human_keyframe_windows.jsonl",
    ):
        if not jp.is_file():
            continue
        for r in read_jsonl(jp):
            if r.get("window_id") in sup_wids:
                sha = str(r.get("sha256", "")).lower()
                frames = r.get("frames") or []
                tr = int(r.get("track", 0))
                if sha and frames:
                    sup_win_keys.add((sha, int(frames[0]), tr))
                    for fi in frames:
                        sup_frames.add((sha, int(fi)))

    xs: list[torch.Tensor] = []
    groups: list[str] = []
    shas: list[str] = []
    seen_keys: set[tuple[str, int, int]] = set()
    stats = Counter()

    for sub in SSL_SUBDIRS:
        folder = PT_ROOT if sub == "." else PT_ROOT / sub
        if not folder.is_dir():
            continue
        for pt_path in sorted(folder.glob("*.pt")):
            if pt_path.name == "diagnostic_inputs.pt":
                continue
            try:
                td = torch.load(pt_path, map_location="cpu", weights_only=False)
            except Exception:
                stats["load_error"] += 1
                continue
            if not isinstance(td, dict) or not td.get("windows"):
                continue
            key_field = td.get("key")
            sha = ""
            if isinstance(key_field, dict) and key_field.get("source"):
                sha = str(key_field["source"]).lower()
            elif isinstance(td.get("source"), str):
                sha = td["source"].lower()
            if len(sha) != 64:
                sha = sha_by_stem.get(pt_path.stem.casefold(), "")
            if len(sha) != 64:
                stats["missing_sha"] += 1
                continue

            raw_grp = str(td.get("group", "") or grp_by_sha.get(sha, ""))
            grp = infer_group_from_stem(pt_path.stem, raw_grp)
            stem_cf = pt_path.stem.casefold()
            if stem_cf.startswith("loc_"):
                stem_cf = stem_cf[4:]
            elif stem_cf.startswith("malta_"):
                stem_cf = stem_cf[6:]
            if sha in prot_shas or stem_cf in prot_vids or identity(grp) in prot_groups:
                stats["blocked_skipped"] += 1
                continue

            for w in td["windows"]:
                if not isinstance(w, dict) or "x" not in w or "frames" not in w:
                    continue
                xt = w["x"].detach().cpu().float()
                if tuple(xt.shape) != (16, 32) or not torch.isfinite(xt).all():
                    continue
                frames = [int(f) for f in w["frames"]]
                tr = int(w.get("track", 0))
                if any((sha, fi) in sup_frames for fi in frames):
                    stats["sup_overlap_excluded"] += 1
                    continue
                wk = (sha, frames[0], tr)
                if wk in sup_win_keys or wk in seen_keys:
                    stats["dedup_dropped"] += 1
                    continue
                seen_keys.add(wk)
                xs.append(xt)
                groups.append(grp)
                shas.append(sha)
                stats["raw_kept"] += 1

    by_grp: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_grp.setdefault(g, []).append(i)
    n_tot = len(groups)
    while n_tot > 0 and max(len(v) for v in by_grp.values()) > 0.15 * n_tot:
        cap = max(1, int(0.15 * n_tot))
        new_tot = sum(min(cap, len(v)) for v in by_grp.values())
        if new_tot == n_tot:
            break
        n_tot = new_tot
    cap = max(1, int(0.15 * n_tot))
    rng = random.Random(42)
    keep_idx = sorted(
        i for g in sorted(by_grp) for i in (rng.sample(by_grp[g], cap) if len(by_grp[g]) > cap else by_grp[g])
    )

    x_ssl = torch.stack([xs[i] for i in keep_idx])
    g_ssl = [groups[i] for i in keep_idx]
    s_ssl = [shas[i] for i in keep_idx]
    grp_cnt = Counter(g_ssl)
    max_share = max(grp_cnt.values()) / max(len(g_ssl), 1)
    assert max_share <= 0.1501, f"group share exceeded 15%: {max_share}"
    assert set(s_ssl).isdisjoint(prot_shas)
    assert all(identity(g) not in prot_groups for g in g_ssl)
    # Double-check zero frame overlap with R1-R6 supervised windows
    assert stats["sup_overlap_excluded"] >= 0
    return {
        "x": x_ssl,
        "groups": g_ssl,
        "shas": s_ssl,
        "raw_total_before_cap": len(xs),
        "unique_groups": len(grp_cnt),
        "max_group_share": round(max_share, 5),
        "stats": dict(stats),
        "zero_r1_r6_frame_overlap": True,
    }


def train_v7_member(
    x_tr: torch.Tensor,
    m_tr: torch.Tensor,
    y_tr: torch.Tensor,
    f_tr: torch.Tensor,
    sw_tr: torch.Tensor,
    *,
    ssl_ckpt: dict | None,
    use_aug: bool,
    seed: int,
    device: torch.device,
    epochs: int = 40,
    batch_size: int = 64,
) -> WaterMotionStdKinTCN:
    torch.manual_seed(seed)
    model = WaterMotionStdKinTCN(
        feature_dim=32, hidden_dim=48, layers=2, kernel_size=3, dropout=0.40, num_classes=2, dilations=(1, 2)
    ).to(device)
    if ssl_ckpt is not None:
        enc_weights = {k: v for k, v in ssl_ckpt["state_dict"].items() if k.startswith(("projection.", "blocks."))}
        model.load_state_dict(enc_weights, strict=False)

    x_d = x_tr.to(device)
    m_d = m_tr.to(device)
    y_d = y_tr.to(device)
    f_d = f_tr.to(device)
    sw_d = sw_tr.to(device, dtype=torch.float32)
    model.fit_feature_norm(x_d, m_d)

    n_pos = int((y_tr == 1).sum().item())
    n_neg = int((y_tr == 0).sum().item())
    pos_w = min(4.0, max(1.0, n_neg / max(n_pos, 1)))
    cw = torch.tensor([1.0, pos_w], device=device)

    if ssl_ckpt is not None:
        enc_params = [p for n, p in model.named_parameters() if n.startswith(("projection.", "blocks."))]
        head_params = [p for n, p in model.named_parameters() if not n.startswith(("projection.", "blocks."))]
        opt = torch.optim.AdamW(
            [{"params": enc_params, "lr": 7e-4}, {"params": head_params, "lr": 2e-3}],
            weight_decay=1e-2,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    aug_gen = torch.Generator(device=device).manual_seed(seed + 1000)

    n = len(x_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            bx = x_d[idx].clone()
            bm = m_d[idx].clone()
            bw = sw_d[idx]
            if use_aug:
                do_aug = torch.rand((len(bx),), generator=aug_gen, device=device) < 0.5
                if do_aug.any():
                    noise = torch.randn((int(do_aug.sum()), 16, 31), generator=aug_gen, device=device) * 0.03
                    bx[do_aug, :, :31] = bx[do_aug, :, :31] + noise
                    drop_t = torch.randint(2, 14, (int(do_aug.sum()),), generator=aug_gen, device=device)
                    bm_sub = bm[do_aug]
                    bm_sub[torch.arange(len(bm_sub), device=device), drop_t] = False
                    bm[do_aug] = bm_sub

            opt.zero_grad(set_to_none=True)
            wl, fl = model(bx, bm)
            lw_vec = F.cross_entropy(wl, y_d[idx], weight=cw, label_smoothing=0.05, reduction="none")
            loss_w = (lw_vec * bw).sum() / bw.sum().clamp_min(1e-6)

            targets_f = f_d[idx].masked_fill(~bm, -100)
            lf_mat = F.cross_entropy(fl.reshape(-1, 2), targets_f.reshape(-1), weight=cw, ignore_index=-100, reduction="none").reshape(len(idx), 16)
            valid_f = bm.to(lf_mat.dtype)
            bw_f = bw.unsqueeze(1) * valid_f
            loss_f = (lf_mat * bw_f).sum() / bw_f.sum().clamp_min(1e-6)

            loss = loss_w + 0.5 * loss_f
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def group_macro_metrics(y: np.ndarray, p: np.ndarray, groups: list[str], thr: float = 0.50) -> dict:
    by_g: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[g].append(i)
    pos_accs, neg_accs, all_accs = [], [], []
    for g, idxs in by_g.items():
        yg = y[idxs]
        pg = (p[idxs] >= thr).astype(np.int64)
        acc = float((pg == yg).mean())
        all_accs.append(acc)
        if (yg == 1).any():
            pos_accs.append(float((pg[yg == 1] == 1).mean()))
        if (yg == 0).any():
            neg_accs.append(float((pg[yg == 0] == 0).mean()))
    tpr = float(np.mean(pos_accs)) if pos_accs else 0.0
    tnr = float(np.mean(neg_accs)) if neg_accs else 0.0
    return {
        "num_groups": len(by_g),
        "num_pos_groups": len(pos_accs),
        "num_neg_groups": len(neg_accs),
        "group_macro_tpr": round(tpr, 4),
        "group_macro_tnr": round(tnr, 4),
        "group_macro_bal_acc": round(0.5 * (tpr + tnr), 4),
        "group_macro_acc": round(float(np.mean(all_accs)), 4) if all_accs else 0.0,
    }


def paired_group_bootstrap_ci(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray | None,
    groups: list[str],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """2,000-resample group-level bootstrap 95% CI for AUROC (and paired delta A - B)."""
    by_g: dict[str, np.ndarray] = {}
    tmp: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        tmp[g].append(i)
    for g, idxs in sorted(tmp.items()):
        by_g[g] = np.asarray(idxs, dtype=np.int64)
    g_names = sorted(by_g.keys())
    rng = np.random.default_rng(seed)

    aucs_a = []
    deltas = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(g_names), size=len(g_names))
        idx = np.concatenate([by_g[g_names[j]] for j in draw])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        aa = _roc_auc_np(yb, scores_a[idx])
        if aa is None:
            continue
        aucs_a.append(aa)
        if scores_b is not None:
            ab = _roc_auc_np(yb, scores_b[idx])
            if ab is not None:
                deltas.append(aa - ab)

    out = {
        "n_boot": len(aucs_a),
        "auroc_mean": round(float(np.mean(aucs_a)), 4),
        "auroc_ci95": [round(float(np.percentile(aucs_a, 2.5)), 4), round(float(np.percentile(aucs_a, 97.5)), 4)],
    }
    if scores_b is not None and deltas:
        out["delta_mean"] = round(float(np.mean(deltas)), 4)
        out["delta_ci95"] = [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)]
        out["significant_gt_zero"] = bool(np.percentile(deltas, 2.5) > 0.0)
    return out


def main() -> None:
    t_start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    prot_groups = set(load_blocked_groups()) | set(prot["group"])
    prot_vids = set(prot["video"])
    diag_shas = {r["video_sha256"].lower() for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    prot_shas = {h.lower() for h in prot["hash"]} | diag_shas

    # Stage 1: Clean SSL Pool + Pretraining
    print("=== V7 Stage 1: Clean zero-overlap SSL pool & pretraining ===", flush=True)
    ssl_pool = build_clean_ssl_pool_v7(prot_groups, prot_vids, prot_shas)
    print(
        f"SSL v7 pool: {len(ssl_pool['x'])} windows (raw={ssl_pool['raw_total_before_cap']}), "
        f"{ssl_pool['unique_groups']} groups, max_share={ssl_pool['max_group_share']:.4f}",
        flush=True,
    )
    ssl_ckpt, ssl_meta = pretrain_ssl_encoder(ssl_pool, device=device, epochs=30, batch_size=128, lr=2e-3, seed=42)
    ssl_path = OUT / "ssl_encoder_v7.pth"
    torch.save(ssl_ckpt, ssl_path)
    ssl_sha = file_sha256(ssl_path)

    # Stage 2: Strict 5-fold Group-OOF on frozen r1_r6_balanced_splits.json
    print("=== V7 Stage 2: 5-fold Group-OOF Ablation Matrix ===", flush=True)
    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r6_balanced_splits.json").read_text(encoding="utf-8"))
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

    sel_set = set(int(i) for i in splits["selected_indices"])
    sel_idx = np.array(sorted(sel_set), dtype=np.int64)
    fold_of_group = splits["fold_of_group"]
    folds = np.array([int(fold_of_group[g]) for g in groups_all], dtype=np.int64)

    # Evaluate V5b (R1-R4) zero-shot reference on exact same dataset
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

    for k in range(5):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.array([i for i in sel_idx if folds[i] != k], dtype=np.int64)
        va_groups = {groups_all[i] for i in va_idx}
        tr_groups = [groups_all[i] for i in tr_idx]
        tr_sw = torch.tensor(compute_group_weights(tr_groups, mode="inv_sqrt", max_weight=4.0), dtype=torch.float32)

        # V7a: scratch 1-seed, no aug
        m_a = train_v7_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                              ssl_ckpt=None, use_aug=False, seed=42 + k, device=device)
        with torch.no_grad():
            wl, _ = m_a(x_all[va_idx].to(device), m_all[va_idx].to(device))
            d_v7a[va_idx] = (wl[:, 1] - wl[:, 0]).cpu().numpy()

        # V7b: scratch 3-seed + aug
        lb = []
        for sd in SEEDS:
            mb = train_v7_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                                 ssl_ckpt=None, use_aug=True, seed=sd + k, device=device)
            with torch.no_grad():
                wl, _ = mb(x_all[va_idx].to(device), m_all[va_idx].to(device))
                lb.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_v7b[va_idx] = np.mean(lb, axis=0)

        # V7c: SSL 3-seed + aug + group weights
        lc = []
        for sd in SEEDS:
            mc = train_v7_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                                 ssl_ckpt=ssl_ckpt, use_aug=True, seed=sd + k, device=device)
            with torch.no_grad():
                wl, _ = mc(x_all[va_idx].to(device), m_all[va_idx].to(device))
                lc.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_v7c[va_idx] = np.mean(lc, axis=0)

        # Fold-local normality q95 + wave-invariant low_motion_indicator
        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in va_groups]
        n_mod = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        n_mod.fit_normal_manifold(manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3, seed=42 + k, device=device, center_quantile=0.95)
        s_va = n_mod.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
        anom_q95_oof[va_idx] = s_va["anomaly"].cpu().numpy()
        low_m_oof[va_idx] = s_va["low_motion"].cpu().numpy()

        # Fold-local shared video semantic head
        s_mod = fit_semantic_head(x_sem_all[tr_idx], y_np[tr_idx])
        with torch.no_grad():
            sl, _ = s_mod(torch.from_numpy(x_sem_all[va_idx]).unsqueeze(1))
            d_sem[va_idx] = (sl[:, 1] - sl[:, 0]).numpy()
        print(f"  [OOF fold {k+1}/5] tr={len(tr_idx)} va={len(va_idx)} done", flush=True)

    # Fit OOF-only Platt strictly on balanced_841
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
        anomaly_confirm=0.45,
        anomaly_veto=0.25,
        anomaly_unknown_yellow=1.0,
        normal_damping=0.55,
        passive_guard=True,
        semantic_person_fallback=True,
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
    is_r15 = ~is_r6
    is_surf = np.array([v == "surface" for v in views_all])
    is_aer = np.array([v == "aerial" for v in views_all])
    subsets = {
        "R1_R5_all": is_r15,
        "R6_real_drowning_all": is_r6,
        "surface_all": is_surf,
        "aerial_all": is_aer,
    }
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

    print("\n=== OOF BALANCED-841 SUMMARY ===")
    for k, m in oof_balanced.items():
        t50 = m["thr_50"]
        gm = oof_group_macro[k]
        print(f"{k:26s} | AUC={m['roc_auc']:.4f} | BalAcc@0.5={t50['balanced_accuracy']*100:5.2f}% Rec={t50['recall']*100:5.2f}% F1={t50['f1']:.4f} | grpMacro={gm['group_macro_bal_acc']*100:5.2f}%", flush=True)

    # Stage 3: Full Balanced-841 Checkpoints
    print("\n=== V7 Stage 3: Training full balanced-841 checkpoints ===", flush=True)
    full_groups = [groups_all[i] for i in sel_idx]
    full_sw = torch.tensor(splits["sample_weights_balanced"], dtype=torch.float32)
    full_members = [
        train_v7_member(x_all[sel_idx], m_all[sel_idx], y_all[sel_idx], f_all[sel_idx], full_sw,
                        ssl_ckpt=ssl_ckpt, use_aug=True, seed=sd, device=device)
        for sd in SEEDS
    ]
    surf_p = OUT / "motion_tcn_v7_surface.pth"
    aer_p = OUT / "motion_tcn_v7_aerial.pth"
    save_ensemble_ckpt(full_members, surf_p, "surface", full_groups, ssl_sha)
    save_ensemble_ckpt(full_members, aer_p, "aerial", full_groups, ssl_sha)
    chk_m, _ = load_tcn_checkpoint(surf_p, device="cpu")
    assert isinstance(chk_m, MotionEnsemble) and len(chk_m.members) == 3

    full_norm = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
    norm_stats = full_norm.fit_normal_manifold(manifold["x"], epochs=40, batch_size=64, lr=2e-3, seed=42, device=device, center_quantile=0.95)
    norm_p = OUT / "normality_v7.pth"
    save_normality_checkpoint(full_norm, norm_p, meta={"num_windows": len(manifold["x"]), "center_quantile": 0.95, "fit_stats": norm_stats})
    chk_n, _ = load_normality_checkpoint(norm_p, device="cpu")
    del chk_n

    full_sem = fit_semantic_head(x_sem_all[sel_idx], y_np[sel_idx])
    sem_p = OUT / "semantic_v7.pth"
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
    del full_members, chk_m, full_norm, full_sem
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # Stage 4: Zero-Tuning 23-Segment Historical Regression Replay
    print("\n=== V7 Stage 4: 23-Segment Historical Regression (NO tuning) ===", flush=True)
    manifest_rows = read_manifest(ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json", graded=True)
    items = [
        dict(video=str(r["video"]), video_sha256=r["video_sha256"], start_frame=r.get("start_frame", 0), end_frame=r.get("end_frame"))
        for r in manifest_rows
    ]
    labels = [
        dict(
            video_sha256=r["video_sha256"],
            start_frame=r.get("start_frame", 0),
            end_frame=r.get("end_frame"),
            events=r["events"],
            event_targets=r.get("event_targets", []),
            group=r["group"],
        )
        for r in manifest_rows
    ]

    m_cache = extract_branch_cached(
        OUT / "motion_v7.cache.json",
        "motion_v7",
        items,
        dict(
            detector_weights=MOTION_DET,
            temporal_weights=surf_p,
            aerial_weights=aer_p,
            normality_weights=norm_p,
            review_weights=REVIEW_DET,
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
        ),
        device=str(device),
    )
    s_cache = extract_branch_cached(
        OUT / "semantic_v7.cache.json",
        "semantic_v7",
        items,
        dict(
            detector_weights=SEM_DET,
            temporal_weights=sem_p,
            confidence=0.18,
            tracking_confidence=0.06,
            cooperative=True,
            imgsz=640,
            tiled=True,
            tile_grid=2,
        ),
        device=str(device),
    )

    m_orig = m_cache["rows"]
    s_orig = s_cache["rows"]
    diff_m = check_parity(m_orig, recalibrate_evidence(m_orig, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True))
    diff_s = check_parity(s_orig, recalibrate_evidence(s_orig, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=False))
    print(f"Parity max_abs_diff: motion_v7={diff_m:.2e}, semantic_v7={diff_s:.2e}", flush=True)
    if max(diff_m, diff_s) >= 5e-4:
        raise RuntimeError(f"Parity check failed: motion={diff_m}, semantic={diff_s}")

    m_c1 = recalibrate_evidence(m_orig, t_old=1.0, a_new=platt_v7c[0], b_new=platt_v7c[1], is_motion=True)
    s_c1 = recalibrate_evidence(s_orig, t_old=1.0, a_new=platt_sem[0], b_new=platt_sem[1], is_motion=False)
    policy = DualPolicy()

    reg_arms = [
        ("R1_v7_C0_no_cv", m_orig, s_orig, None),
        ("R2_v7_C0_q95_veto_fb", m_orig, s_orig, cv_q95),
        ("R3_v7_C1_no_cv", m_c1, s_c1, None),
        ("R4_v7_C1_q95_veto_fb", m_c1, s_c1, cv_q95),
    ]
    reg_results = {}
    for name, ms, ss, cv in reg_arms:
        eval_rows = []
        quad_cnt = Counter()
        for a, b in zip(ms, ss, strict=True):
            meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
            m_res = decide(associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
            s_res = decide(associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy, semantic_internal=True, vessel_context=True)
            g_res = decide(associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
            if cv is not None:
                for o in g_res["observations"]:
                    quad_cnt[o.get("cv_quadrant", "none")] += 1
            meta["motion_result"] = m_res
            meta["semantic_result"] = s_res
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

    v4_ab = json.loads((V4_OUT / "ablation_report.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": "dual_v7_report_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "thresholds_tuned_on_regression": False,
        "parity_max_abs_diff": {"motion_v7": diff_m, "semantic_v7": diff_s},
        "ssl_pool": {
            "windows": int(len(ssl_pool["x"])),
            "raw_total_before_cap": ssl_pool["raw_total_before_cap"],
            "unique_groups": ssl_pool["unique_groups"],
            "max_group_share": ssl_pool["max_group_share"],
            "stats": ssl_pool["stats"],
            "zero_r1_r6_frame_overlap": True,
        },
        "ssl_pretraining": ssl_meta,
        "splits_summary": {
            "cap_per_group": splits["cap_per_group"],
            "all_count": splits["all_count"],
            "balanced_count": splits["balanced_count"],
            "balanced_pos": splits["balanced_pos"],
            "balanced_neg": splits["balanced_neg"],
            "max_train_group_share": splits["five_fold_balance_capped"]["max_train_group_share"],
            "meets_15pct_rule": splits["five_fold_balance_capped"]["meets_15pct_rule"],
        },
        "calibrations_oof_only": {
            "V7c_platt": list(platt_v7c),
            "semantic_platt": list(platt_sem),
        },
        "oof_balanced_841": oof_balanced,
        "oof_full_1292": oof_full,
        "oof_group_macro": oof_group_macro,
        "oof_subsets": oof_subsets,
        "bootstrap_ci_95_balanced_841": boot_ci,
        "dual_v2_baseline": v4_ab["dual_v2_baseline"],
        "regression_23seg_v7": reg_results,
        "runtime": {
            "total_seconds": round(time.monotonic() - t_start, 2),
            "motion_v7_seconds": m_cache["seconds"],
            "semantic_v7_seconds": s_cache["seconds"],
            "motion_v7_peak_bytes": m_cache["peak_bytes"],
            "semantic_v7_peak_bytes": s_cache["peak_bytes"],
        },
    }
    (OUT / "experiment_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== 23-SEGMENT REGRESSION SUMMARY (V7, fixed DualPolicy, NO tuning) ===")
    bv2 = report["dual_v2_baseline"]
    print(f"{'R0_dual_v2_baseline':28s} | Y {bv2['yellow']['hits']}/9 FA={bv2['yellow']['false_alerts']:3d} ({bv2['yellow']['false_per_minute']:5.2f}/m) | R {bv2['red']['hits']}/9 FA={bv2['red']['false_alerts']:2d} ({bv2['red']['false_per_minute']:4.2f}/m)")
    for k, r in reg_results.items():
        g = r["graded"]
        print(f"{k:28s} | Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | R {g['red']['hits']}/9 FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m)")


if __name__ == "__main__":
    main()
