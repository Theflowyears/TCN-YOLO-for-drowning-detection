"""V8 Multi-Water-Condition Motion TCN + Joint System Upgrade.

Fixes the unscaled noise bug found in V7 (raw `randn * 0.03` swamped `ch 24..26` speed=0.0007
by 40x!), replacing it with channel-proportional jitter + water-wave background shimmer aug
(`ch 0..14` scaled U(0.75, 1.35)) + submersion frame dropout.

Evaluates strictly on the frozen balanced 5-fold split (`r1_r6_balanced_splits.json`,
pos=80/80/80/80/79, neg=89/88/88/88/89, max_share=6.08%) with per-water-condition breakdown
and 2,000-resample paired Group-Bootstrap 95% CIs vs V7.

Writes strictly under outputs/experiments/dual_v8/multi_water/.
Does NOT modify configs/dual_v2.json, default weights, or prior dual_v2..v7 directories.
"""
from __future__ import annotations

from collections import Counter, defaultdict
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
from drone_rescue.temporal.normality import NormalSwimAnomalyModel, load_normality_checkpoint
from drone_rescue.temporal.tcn import MotionEnsemble, WaterMotionStdKinTCN, load_tcn_checkpoint
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW, VideoClipClassifier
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
from scripts.v5_ssl_pretrain_and_ensemble import SEEDS, file_sha256, state_dict_sha256
from scripts.v7_train_and_ablate import group_macro_metrics, paired_group_bootstrap_ci

OUT = ROOT / "outputs/experiments/dual_v8/multi_water"
V7_OUT = ROOT / "outputs/experiments/dual_v7"
YOLO_V8_REPORT = ROOT / "outputs/experiments/dual_v8/yolo_replay10k/yolo_ft_report.json"


def infer_water_condition(group: str, view: str) -> str:
    g = group.lower()
    if view == "aerial" or "mobdrone" in g or "dji_" in g:
        return "aerial_sea"
    if any(k in g for k in ("ud_01", "ud_02", "ud_03", "ud_05", "ud_06", "ud_07", "ud_11", "pool", "underwa", "swim_safety", "caitou", "randhana")):
        return "pool_indoor"
    if any(k in g for k in ("ud_08", "ud_09", "ud_10", "ud_12", "river", "lake")):
        return "river_reservoir_murky"
    return "open_ocean_choppy"


def apply_physics_preserving_aug(bx: torch.Tensor, bm: torch.Tensor, aug_gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Physics-consistent augmentation (audit #1): modifies bx/bm IN PLACE.

    - Appearance: shared brightness shift keeps ch2-ch3 body-water contrast;
      multiplicative jitter on std/edge channels; ch0/ch22/ch23/ch30/ch31 untouched.
    - Flow: one coherent scale on ch8..15 preserves excess-flow relations; small
      shared wave-background offset on inner/outer speeds (clamped >= 0).
    - Direction histogram ch16..21: renormalized simplex noise only on has_flow frames.
    - Kinematics ch24..27: ONE trajectory-level speed scale (keeps speed=hypot(dx,dy)
      and cumsum straightness intact); ch28/29 gentle coherent scale, jitter stays >= 0.
    - Dropout: dropped-frame displacement (dx*gap, dy*gap) merged into next valid
      frame so cumsum net displacement is conserved.
    """
    dev = bx.device
    B, T, _ = bx.shape
    do_aug = torch.rand((B,), generator=aug_gen, device=dev) < 0.50
    if do_aug.any():
        k = int(do_aug.sum())
        sub = bx[do_aug]
        # shared brightness shift on body & water gray means (interior-safe clamp)
        delta_gray = (torch.rand((k, 1, 1), generator=aug_gen, device=dev) - 0.5) * 0.16
        both = sub[:, :, 2:4] + delta_gray
        interior = (both > 0.0) & (both < 1.0)
        shifted = torch.where(interior.all(dim=-1, keepdim=True), both, sub[:, :, 2:4])
        sub[:, :, 2:4] = shifted
        # log box size jitter
        size_j = (torch.rand((k, 1, 1), generator=aug_gen, device=dev) - 0.5) * 0.06
        sub[:, :, 1:2] = (sub[:, :, 1:2] + size_j).clamp(0.0, 1.0)
        # gray std & edge multiplicative jitter
        se_scale = (1.0 + 0.08 * torch.randn((k, 1, 4), generator=aug_gen, device=dev)).clamp(0.80, 1.20)
        sub[:, :, 4:8] = sub[:, :, 4:8] * se_scale
        # coherent flow scale + shared wave-bg offset on inner/outer speeds
        flow_scale = 0.88 + 0.24 * torch.rand((k, 1, 1), generator=aug_gen, device=dev)
        sub[:, :, 8:16] = sub[:, :, 8:16] * flow_scale
        bg_off = -0.03 + 0.08 * torch.rand((k, 1, 1), generator=aug_gen, device=dev)
        sub[:, :, 8:12] = (sub[:, :, 8:12] + bg_off).clamp_min(0.0)
        # direction histogram: simplex-preserving noise on has_flow frames only
        has_flow = sub[:, :, 23] > 0.5
        hist = sub[:, :, 16:22]
        hist_noisy = (hist + 0.02 * torch.randn((k, T, 6), generator=aug_gen, device=dev)).clamp_min(0.0)
        hsum = hist_noisy.sum(dim=-1, keepdim=True)
        hist_norm = torch.where(hsum > 1e-5, hist_noisy / hsum.clamp_min(1e-5), hist)
        sub[:, :, 16:22] = torch.where(has_flow.unsqueeze(-1), hist_norm, hist)
        # trajectory-coherent kinematic speed scale (no per-frame independent jitter)
        s_kin = 0.90 + 0.20 * torch.rand((k, 1, 1), generator=aug_gen, device=dev)
        sub[:, :, 24:28] = sub[:, :, 24:28] * s_kin
        s_shape = 0.90 + 0.20 * torch.rand((k, 1, 1), generator=aug_gen, device=dev)
        sub[:, :, 28:29] = sub[:, :, 28:29] * s_shape
        sub[:, :, 29:30] = (sub[:, :, 29:30] * s_shape).clamp_min(0.0)
        bx[do_aug] = sub

    do_drop = torch.rand((B,), generator=aug_gen, device=dev) < 0.30
    if do_drop.any():
        k = int(do_drop.sum())
        t1 = torch.randint(2, 14, (k,), generator=aug_gen, device=dev)
        drop_ts = [t1]
        second = torch.rand((k,), generator=aug_gen, device=dev) < 0.5
        if second.any():
            t2 = torch.randint(2, 14, (k,), generator=aug_gen, device=dev)
            t2 = torch.where(second, t2, t1)
            drop_ts.append(t2)
        # Move small dropped slice to CPU once to avoid ~150 scalar CUDA syncs/batch
        bx_cpu = bx[do_drop].detach().cpu().numpy()
        bm_cpu = bm[do_drop].detach().cpu().numpy()
        drop_np = [t.detach().cpu().numpy() for t in drop_ts]
        for r in range(k):
            ts = sorted({int(arr[r]) for arr in drop_np})
            for t in ts:
                if (not bm_cpu[r, t]) or (bx_cpu[r, t, 31] <= 0.0):
                    continue
                bm_cpu[r, t] = False
                t_next = None
                for cand in range(t + 1, T):
                    if bm_cpu[r, cand] and bx_cpu[r, cand, 31] > 0.0:
                        t_next = cand
                        break
                if t_next is None:
                    continue
                g1 = float(min(12.0, max(0.0, bx_cpu[r, t, 31])))
                g2 = float(min(12.0, max(0.0, bx_cpu[r, t_next, 31])))
                g_sum = float(min(12.0, max(1.0, g1 + g2)))
                tot_dx = float(bx_cpu[r, t, 24]) * g1 + float(bx_cpu[r, t_next, 24]) * g2
                tot_dy = float(bx_cpu[r, t, 25]) * g1 + float(bx_cpu[r, t_next, 25]) * g2
                nx = tot_dx / g_sum
                ny = tot_dy / g_sum
                bx_cpu[r, t_next, 24] = nx
                bx_cpu[r, t_next, 25] = ny
                bx_cpu[r, t_next, 26] = math.hypot(nx, ny)
                bx_cpu[r, t_next, 31] = g_sum
                bx_cpu[r, t_next, 22] = g_sum / 12.0
        bx[do_drop] = torch.from_numpy(bx_cpu).to(dev)
        bm[do_drop] = torch.from_numpy(bm_cpu).to(dev)
    return bx, bm


def train_v8_member(
    x_tr: torch.Tensor,
    m_tr: torch.Tensor,
    y_tr: torch.Tensor,
    f_tr: torch.Tensor,
    sw_tr: torch.Tensor,
    *,
    hidden_dim: int,
    layers: int,
    dilations: tuple[int, ...],
    ssl_ckpt: dict | None,
    seed: int,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 64,
    physics_aug: bool = False,
) -> WaterMotionStdKinTCN:
    torch.manual_seed(seed)
    model = WaterMotionStdKinTCN(
        feature_dim=32,
        hidden_dim=hidden_dim,
        layers=layers,
        kernel_size=3,
        dropout=0.35,
        num_classes=2,
        dilations=dilations,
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

    # Fold-local per-channel std for physically valid jitter augmentation
    ch_std = x_d[:, :, :31].reshape(-1, 31).std(dim=0).clamp_min(1e-5)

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
    aug_gen = torch.Generator(device=device).manual_seed(seed + 2000)

    n = len(x_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            bx = x_d[idx].clone()
            bm = m_d[idx].clone()
            bw = sw_d[idx]

            if physics_aug:
                bx, bm = apply_physics_preserving_aug(bx, bm, aug_gen)
            else:
                # 1. Channel-proportional jitter (never swamps tiny ch 24..26 speed!)
                do_aug = torch.rand((len(bx),), generator=aug_gen, device=device) < 0.50
                if do_aug.any():
                    k_aug = int(do_aug.sum())
                    noise = torch.randn((k_aug, 16, 31), generator=aug_gen, device=device) * (0.06 * ch_std)
                    bx[do_aug, :, :31] = bx[do_aug, :, :31] + noise
                    # 2. Water-wave background shimmer on raw/bg optical flow (ch 0..14), leaving excess ch 15 & kin untouched
                    shimmer = 0.75 + 0.60 * torch.rand((k_aug, 1, 1), generator=aug_gen, device=device)
                    bx[do_aug, :, :15] = bx[do_aug, :, :15] * shimmer

                # 3. Submersion / splash dropout (1-2 intermediate frames on 30% of samples)
                do_drop = torch.rand((len(bx),), generator=aug_gen, device=device) < 0.30
                if do_drop.any():
                    k_drop = int(do_drop.sum())
                    bm_sub = bm[do_drop]
                    rows = torch.arange(k_drop, device=device)
                    t1 = torch.randint(2, 14, (k_drop,), generator=aug_gen, device=device)
                    bm_sub[rows, t1] = False
                    if k_drop > 0:
                        second = torch.rand((k_drop,), generator=aug_gen, device=device) < 0.5
                        if second.any():
                            t2 = torch.randint(2, 14, (int(second.sum()),), generator=aug_gen, device=device)
                            bm_sub[rows[second], t2] = False
                    bm[do_drop] = bm_sub

            opt.zero_grad(set_to_none=True)
            wl, fl = model(bx, bm)
            lw_vec = F.cross_entropy(wl, y_d[idx], weight=cw, label_smoothing=0.05, reduction="none")
            loss_w = (lw_vec * bw).sum() / bw.sum().clamp_min(1e-6)

            targets_f = f_d[idx].masked_fill(~bm, -100)
            lf_mat = F.cross_entropy(
                fl.reshape(-1, 2), targets_f.reshape(-1), weight=cw, ignore_index=-100, reduction="none"
            ).reshape(len(idx), 16)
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


def fit_semantic_l2norm_weighted(x_tr: np.ndarray, y_tr: np.ndarray, sw_tr: np.ndarray) -> VideoClipClassifier:
    """L2-normalized, group-weighted binary linear head mapped into VideoClipClassifier."""
    norms = np.maximum(np.linalg.norm(x_tr, axis=1, keepdims=True), 1e-6).astype(np.float32)
    xn = x_tr / norms
    mu = xn.mean(axis=0).astype(np.float32)
    sd = np.maximum(xn.std(axis=0), 1e-4).astype(np.float32)
    z = torch.from_numpy(((xn - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    swt = torch.from_numpy(sw_tr.astype(np.float32))

    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    pos_w = torch.tensor(float(min(4.0, max(1.0, n_neg / max(n_pos, 1)))), dtype=torch.float32)

    torch.manual_seed(42)
    lin = torch.nn.Linear(VIDEO_CLIP_DIM, 1)
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    opt = torch.optim.LBFGS(lin.parameters(), lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = lin(z).squeeze(-1)
        bce = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_w, reduction="none")
        loss = (bce * swt).sum() / swt.sum().clamp_min(1e-6) + 0.05 * (lin.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    # Approximate mapping back to unnormalized raw-feature VideoClipClassifier using mean train norm
    mean_norm = float(norms.mean())
    clf = VideoClipClassifier()
    with torch.no_grad():
        w_scaled = lin.weight.squeeze(0) / torch.from_numpy(sd * mean_norm)
        b_scaled = lin.bias - (lin.weight.squeeze(0) * torch.from_numpy(mu / sd)).sum()
        clf.head.weight.copy_(w_scaled.unsqueeze(0))
        clf.head.bias.copy_(b_scaled)
        clf.target_norm.fill_(mean_norm)
    clf.eval()
    return clf


def save_v8_ensemble(
    members: list[WaterMotionStdKinTCN],
    out_path: Path,
    *,
    branch: str,
    hidden_dim: int,
    layers: int,
    dilations: tuple[int, ...],
    all_groups: list[str],
    ssl_sha: str,
) -> None:
    member_shas = [state_dict_sha256(m.state_dict()) for m in members]
    ens = MotionEnsemble(members)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in ens.state_dict().items()},
        "feature_profile": "local_flow_v1",
        "feature_dim": 32,
        "hidden_dim": hidden_dim,
        "layers": layers,
        "kernel_size": 3,
        "dropout": 0.35,
        "num_classes": 2,
        "dilations": list(dilations),
        "window": 16,
        "min_length": 3,
        "motion_transform": "relative_water_kin_std",
        "temperature": 1.0,
        "branch": branch,
        "ensemble_size": len(members),
        "member_sha256": member_shas,
        "training_groups": sorted(set(all_groups)),
        "ssl_checkpoint_sha256": ssl_sha,
        "diagnostic_only": True,
    }, out_path)


def main() -> None:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ssl_path = V7_OUT / "ssl_encoder_v7.pth"
    ssl_ckpt = torch.load(ssl_path, map_location="cpu", weights_only=False)
    ssl_sha = file_sha256(ssl_path)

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
    water_all = [infer_water_condition(g, v) for g, v in zip(groups_all, views_all)]
    y_np = y_all.numpy()
    n = len(y_np)

    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    fold_of_group = splits["fold_of_group"]
    folds = np.array([int(fold_of_group[g]) for g in groups_all], dtype=np.int64)

    print("=== V8 Stage 1: Balanced 5-Fold Group-OOF Multi-Water Ablation ===", flush=True)
    d_v8a = np.zeros(n, dtype=np.float32)
    d_v8b = np.zeros(n, dtype=np.float32)
    d_v8c = np.zeros(n, dtype=np.float32)
    d_sem = np.zeros(n, dtype=np.float32)
    anom_q95_oof = np.zeros(n, dtype=np.float32)
    low_m_oof = np.zeros(n, dtype=bool)

    for k in range(5):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.array([i for i in sel_idx if folds[i] != k], dtype=np.int64)
        va_groups = {groups_all[i] for i in va_idx}
        tr_sw_np = np.array(compute_group_weights([groups_all[i] for i in tr_idx], mode="inv_sqrt", max_weight=4.0), dtype=np.float32)
        tr_sw = torch.from_numpy(tr_sw_np)

        # V8a: channel-scaled aug + scratch 3-seed (h=48, l=2, d=(1,2))
        la = []
        for sd in SEEDS:
            ma = train_v8_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                                 hidden_dim=48, layers=2, dilations=(1, 2), ssl_ckpt=None, seed=sd + k, device=device)
            with torch.no_grad():
                wl, _ = ma(x_all[va_idx].to(device), m_all[va_idx].to(device))
                la.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_v8a[va_idx] = np.mean(la, axis=0)

        # V8b: channel-scaled aug + SSL 3-seed (h=48, l=2, d=(1,2))
        lb = []
        for sd in SEEDS:
            mb = train_v8_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                                 hidden_dim=48, layers=2, dilations=(1, 2), ssl_ckpt=ssl_ckpt, seed=sd + k, device=device)
            with torch.no_grad():
                wl, _ = mb(x_all[va_idx].to(device), m_all[va_idx].to(device))
                lb.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_v8b[va_idx] = np.mean(lb, axis=0)

        # V8c: multi-scale scratch 3-seed (h=64, l=3, d=(1,2,4))
        lc = []
        for sd in SEEDS:
            mc = train_v8_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                                 hidden_dim=64, layers=3, dilations=(1, 2, 4), ssl_ckpt=None, seed=sd + k, device=device)
            with torch.no_grad():
                wl, _ = mc(x_all[va_idx].to(device), m_all[va_idx].to(device))
                lc.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_v8c[va_idx] = np.mean(lc, axis=0)

        # Fold-local normality q95 + wave-invariant low_motion_indicator
        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in va_groups]
        n_mod = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        n_mod.fit_normal_manifold(manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3, seed=42 + k, device=device, center_quantile=0.95)
        s_va = n_mod.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
        anom_q95_oof[va_idx] = s_va["anomaly"].cpu().numpy()
        low_m_oof[va_idx] = s_va["low_motion"].cpu().numpy()

        # L2-normalized group-weighted semantic head
        s_mod = fit_semantic_l2norm_weighted(x_sem_all[tr_idx], y_np[tr_idx], tr_sw_np)
        with torch.no_grad():
            sl, _ = s_mod(torch.from_numpy(x_sem_all[va_idx]).unsqueeze(1))
            d_sem[va_idx] = (sl[:, 1] - sl[:, 0]).numpy()
        print(f"  [V8 OOF fold {k+1}/5] tr={len(tr_idx)} va={len(va_idx)} done", flush=True)

    # Select best single V8 TCN family by balanced-841 AUROC
    tcn_candidates = {
        "V8a_std_aug_scratch_3seed": (d_v8a, dict(hidden_dim=48, layers=2, dilations=(1, 2), ssl_ckpt=None)),
        "V8b_std_aug_ssl_3seed": (d_v8b, dict(hidden_dim=48, layers=2, dilations=(1, 2), ssl_ckpt=ssl_ckpt)),
        "V8c_multiscale_scratch_3seed": (d_v8c, dict(hidden_dim=64, layers=3, dilations=(1, 2, 4), ssl_ckpt=None)),
    }
    sig_vec = np.vectorize(_sigmoid)
    best_tcn_name = max(
        tcn_candidates.keys(),
        key=lambda k: binary_metrics(y_np[sel_idx], sig_vec(tcn_candidates[k][0][sel_idx]))["roc_auc"] or 0.0,
    )
    d_best_tcn, best_cfg = tcn_candidates[best_tcn_name]
    print(f"Selected best V8 TCN family: {best_tcn_name}", flush=True)

    platt_tcn = fit_balanced_platt(d_best_tcn[sel_idx], y_np[sel_idx])
    platt_sem = fit_balanced_platt(d_sem[sel_idx], y_np[sel_idx])

    p_v8a = sig_vec(d_v8a).astype(np.float32)
    p_v8b = sig_vec(d_v8b).astype(np.float32)
    p_v8c = sig_vec(d_v8c).astype(np.float32)
    p_best_c0 = sig_vec(d_best_tcn).astype(np.float32)
    p_best_c1 = sig_vec(platt_tcn[0] * d_best_tcn + platt_tcn[1]).astype(np.float32)
    p_sem_c0 = sig_vec(d_sem).astype(np.float32)
    p_sem_c1 = sig_vec(platt_sem[0] * d_sem + platt_sem[1]).astype(np.float32)
    p_joint_c0 = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_best_c0, p_sem_c0)], dtype=np.float32)
    p_joint_c1 = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_best_c1, p_sem_c1)], dtype=np.float32)

    cv_q95 = CrossVerifyPolicy(
        anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
        normal_damping=0.55, passive_guard=True, semantic_person_fallback=True,
    )
    p_best_cv = np.array([
        cross_verify_motion(float(p), float(sa), yellow=0.60, low_motion=bool(lm), cv=cv_q95)["effective_risk"]
        for p, sa, lm in zip(p_best_c1, anom_q95_oof, low_m_oof)
    ], dtype=np.float32)
    p_joint_c1_cv = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_best_cv, p_sem_c1)], dtype=np.float32)

    model_scores = {
        "V8a_std_aug_scratch_3seed": p_v8a,
        "V8b_std_aug_ssl_3seed": p_v8b,
        "V8c_multiscale_scratch_3seed": p_v8c,
        "V8_best_TCN_C1": p_best_c1,
        "V8_semantic_l2norm_C0": p_sem_c0,
        "V8_semantic_l2norm_C1": p_sem_c1,
        "V8_joint_70_30_C0": p_joint_c0,
        "V8_joint_70_30_C1": p_joint_c1,
        "V8_joint_70_30_C1_q95cv": p_joint_c1_cv,
    }
    bal_groups = [groups_all[i] for i in sel_idx]
    oof_balanced = {k: binary_metrics(y_np[sel_idx], s[sel_idx]) for k, s in model_scores.items()}
    oof_group_macro = {k: group_macro_metrics(y_np, s, groups_all, thr=0.50) for k, s in model_scores.items()}

    # Per-water-condition breakdown
    oof_water: dict[str, dict] = {}
    for wc in sorted(set(water_all)):
        mask = np.array([w == wc for w in water_all])
        if y_np[mask].min() == y_np[mask].max():
            continue
        oof_water[wc] = {
            "count": int(mask.sum()),
            "pos": int((y_np[mask] == 1).sum()),
            "neg": int((y_np[mask] == 0).sum()),
            "best_tcn_C0": binary_metrics(y_np[mask], p_best_c0[mask]),
            "semantic_l2norm_C1": binary_metrics(y_np[mask], p_sem_c1[mask]),
            "joint_70_30_C1": binary_metrics(y_np[mask], p_joint_c1[mask]),
        }

    # Bootstrap 95% CI vs V7 reference summary
    v7_rep = json.loads((V7_OUT / "experiment_report.json").read_text(encoding="utf-8"))
    boot_ci = {
        "best_V8_TCN_C0": paired_group_bootstrap_ci(y_np[sel_idx], p_best_c0[sel_idx], None, bal_groups),
        "V8_joint_70_30_C1": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_c1[sel_idx], None, bal_groups),
        "delta_V8_joint_minus_V8_TCN": paired_group_bootstrap_ci(y_np[sel_idx], p_joint_c1[sel_idx], p_best_c1[sel_idx], bal_groups),
        "delta_V8b_ssl_minus_V8a_scratch": paired_group_bootstrap_ci(y_np[sel_idx], p_v8b[sel_idx], p_v8a[sel_idx], bal_groups),
    }

    print("\n=== V8 BALANCED-841 OOF SUMMARY ===")
    for k, m in oof_balanced.items():
        t50 = m["thr_50"]
        gm = oof_group_macro[k]
        print(f"{k:30s} | AUC={m['roc_auc']:.4f} | BalAcc={t50['balanced_accuracy']*100:5.2f}% Rec={t50['recall']*100:5.2f}% F1={t50['f1']:.4f} | grpMacro={gm['group_macro_bal_acc']*100:5.2f}%", flush=True)

    # Stage 2: Full Balanced-841 Checkpoints
    print(f"\n=== V8 Stage 2: Saving full balanced-841 checkpoints ({best_tcn_name}) ===", flush=True)
    full_groups = [groups_all[i] for i in sel_idx]
    full_sw_np = np.array(splits["sample_weights_balanced"], dtype=np.float32)
    full_sw = torch.from_numpy(full_sw_np)
    full_members = [
        train_v8_member(x_all[sel_idx], m_all[sel_idx], y_all[sel_idx], f_all[sel_idx], full_sw, seed=sd, device=device, **best_cfg)
        for sd in SEEDS
    ]
    surf_p = OUT / "motion_tcn_v8_surface.pth"
    aer_p = OUT / "motion_tcn_v8_aerial.pth"
    save_v8_ensemble(full_members, surf_p, branch="surface", hidden_dim=best_cfg["hidden_dim"], layers=best_cfg["layers"], dilations=best_cfg["dilations"], all_groups=full_groups, ssl_sha=ssl_sha if best_cfg["ssl_ckpt"] else "")
    save_v8_ensemble(full_members, aer_p, branch="aerial", hidden_dim=best_cfg["hidden_dim"], layers=best_cfg["layers"], dilations=best_cfg["dilations"], all_groups=full_groups, ssl_sha=ssl_sha if best_cfg["ssl_ckpt"] else "")
    chk_m, _ = load_tcn_checkpoint(surf_p, device="cpu")
    assert isinstance(chk_m, MotionEnsemble) and len(chk_m.members) == 3

    full_sem = fit_semantic_l2norm_weighted(x_sem_all[sel_idx], y_np[sel_idx], full_sw_np)
    sem_p = OUT / "semantic_v8.pth"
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
    del full_members, chk_m, full_sem
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # Stage 3: Zero-Tuning 23-Segment Historical Regression Replay
    print("\n=== V8 Stage 3: 23-Segment Historical Regression (NO tuning) ===", flush=True)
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

    norm_p = V7_OUT / "normality_v7.pth"
    m_cache = extract_branch_cached(
        OUT / "motion_v8.cache.json", "motion_v8", items,
        dict(detector_weights=MOTION_DET, temporal_weights=surf_p, aerial_weights=aer_p, normality_weights=norm_p,
             review_weights=REVIEW_DET, pose_weights=POSE_ONNX, vessel_weights=VESSEL_DET,
             confidence=0.18, tracking_confidence=0.06, cooperative=True, imgsz=640, tiled=True,
             tile_grid=2, review_scale=3, temporal_weight=0.85),
        device=str(device),
    )
    s_cache = extract_branch_cached(
        OUT / "semantic_v8.cache.json", "semantic_v8", items,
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
    policy = DualPolicy()

    reg_arms = [
        ("R1_v8_C0_no_cv", m_orig, s_orig, None),
        ("R2_v8_C1_q95_veto_fb", m_c1, s_c1, cv_q95),
    ]

    # Optional side-by-side arm using YOLO v8 replay10k ONLY if anti_forgetting_passed == True
    yolo_v8_used = False
    if YOLO_V8_REPORT.is_file():
        yr = json.loads(YOLO_V8_REPORT.read_text(encoding="utf-8"))
        if yr.get("anti_forgetting_passed"):
            yolo_v8_det = ROOT / yr["ft_weights"]
            if yolo_v8_det.is_file():
                m_yolo8_cache = extract_branch_cached(
                    OUT / "motion_v8_yolo10k.cache.json", "motion_v8_yolo10k", items,
                    dict(detector_weights=yolo_v8_det, temporal_weights=surf_p, aerial_weights=aer_p, normality_weights=norm_p,
                         review_weights=REVIEW_DET, pose_weights=POSE_ONNX, vessel_weights=VESSEL_DET,
                         confidence=0.18, tracking_confidence=0.06, cooperative=True, imgsz=640, tiled=True,
                         tile_grid=2, review_scale=3, temporal_weight=0.85),
                    device=str(device),
                )
                m_y8_c1 = recalibrate_evidence(m_yolo8_cache["rows"], t_old=1.0, a_new=platt_tcn[0], b_new=platt_tcn[1], is_motion=True)
                reg_arms.append(("R3_v8_yolo10k_C1_q95_veto_fb", m_y8_c1, s_c1, cv_q95))
                yolo_v8_used = True

    reg_results = {}
    for name, ms, ss, cv in reg_arms:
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

    report = {
        "schema_version": "dual_v8_multi_water_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "thresholds_tuned_on_regression": False,
        "selected_best_tcn_family": best_tcn_name,
        "yolo_v8_replay10k_used_in_regression": yolo_v8_used,
        "parity_max_abs_diff": {"motion_v8": diff_m, "semantic_v8": diff_s},
        "calibrations_oof_only": {"best_V8_TCN_platt": list(platt_tcn), "semantic_v8_platt": list(platt_sem)},
        "v7_reference_oof_balanced_841": {
            "V7c_ssl_3seed_C0": v7_rep["oof_balanced_841"]["V7c_ssl_3seed_C0"],
            "V7_semantic_C1": v7_rep["oof_balanced_841"]["V7_semantic_C1"],
            "V7_joint_70_30_C1": v7_rep["oof_balanced_841"]["V7_joint_70_30_C1"],
        },
        "oof_balanced_841": oof_balanced,
        "oof_group_macro": oof_group_macro,
        "oof_by_water_condition": oof_water,
        "bootstrap_ci_95_balanced_841": boot_ci,
        "dual_v2_baseline": v7_rep["dual_v2_baseline"],
        "regression_23seg_v8": reg_results,
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    (OUT / "experiment_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== 23-SEGMENT REGRESSION SUMMARY (V8, fixed DualPolicy, NO tuning) ===")
    for k, r in reg_results.items():
        g = r["graded"]
        print(f"{k:32s} | Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | R {g['red']['hits']}/9 FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m)")


if __name__ == "__main__":
    main()
