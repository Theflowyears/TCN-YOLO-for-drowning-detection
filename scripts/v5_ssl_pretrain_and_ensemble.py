"""V5 Controlled Experiment: SSL-Pretrained + 3-Seed MotionEnsemble vs dual_v4.

Stages (strictly under outputs/experiments/dual_v5/):
  1. Build clean, leak-free, group-balanced (<=15%/group) SSL motion window pool
     excluding ALL holdouts, diagnostic regression SHAs, and supervised R1-R4 windows.
  2. Causal masked-motion SSL pretraining (`ssl_encoder_v5.pth`).
  3. Apples-to-apples 5-fold group-OOF comparison on identical folds to dual_v4:
     - V4 single-seed reference (loaded from dual_v4/ablation_report.json)
     - V5a_scratch_3seed (compact + jitter aug + 3-seed ensemble, no SSL init)
     - V5b_ssl_3seed (SSL init + jitter aug + 3-seed ensemble)
  4. Save clean 3-seed MotionEnsemble checkpoints:
     - motion_tcn_v5_surface.pth / motion_tcn_v5_aerial.pth
  5. End-to-end 23-segment historical regression (reusing semantic_v4.cache.json
     and normality_v4.pth, ZERO threshold tuning on regression!).

Does NOT modify dual_v2/, dual_v4/, configs/dual_v2.json, or any default weights.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gc
import hashlib
import io
import json
import random
import re
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, cross_verify_motion, decide, fuse
from drone_rescue.temporal.normality import NormalSwimAnomalyModel, load_normality_checkpoint
from drone_rescue.temporal.tcn import MotionEnsemble, WaterMotionStdKinTCN, load_tcn_checkpoint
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
    SUP,
    VESSEL_DET,
    assign_balanced_folds,
    binary_metrics,
    build_purified_normal_manifold,
    extract_branch_cached,
    fit_semantic_head,
    read_jsonl,
)

PT_ROOT = ROOT / "outputs/experiments/dual_v3/pretraining"
OUT = ROOT / "outputs/experiments/dual_v5"
V4_OUT = ROOT / "outputs/experiments/dual_v4"
SEEDS = (42, 123, 2026)

SSL_SUBDIRS = (
    ".",
    "civilian_drowning",
    "concurrent/rescue_pool",
    "concurrent/rescue_surf",
    "dvids_extra",
    "dvids_new",
    "mob",
    "rescue_next",
    "rescue_pool",
    "rescue_surf",
    "rescue_surf_medium",
    "round4_expansion",
)


def state_dict_sha256(sd: dict) -> str:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in sorted(sd.items())}, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def infer_group_from_stem(stem: str, fallback: str = "") -> str:
    if fallback:
        return fallback
    clean = re.sub(r"^(loc_|malta_)", "", stem)
    if clean.startswith("DJI_"):
        return "mobdrone:official_training"
    if "DIVE_P" in clean:
        m = re.search(r"P\d{3}", clean)
        return f"malta:{m.group(0).lower()}" if m else f"malta:{clean.lower()}"
    if clean.isdigit():
        return f"dvids:{clean}"
    return f"ssl:{clean.lower()}"


def build_clean_ssl_pool(prot_groups: set[str], prot_vids: set[str], prot_shas: set[str]) -> dict:
    # Build lookup maps from raw inventory & acquisition manifests
    sha_by_stem: dict[str, str] = {}
    grp_by_sha: dict[str, str] = {}

    for inv_p in (
        CAT / "train_video_raw_inventory.jsonl",
    ):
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

    # Build supervised R1-R4 exclusion set: (sha256, frame_idx)
    sup_tcn = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sup_wids = set(sup_tcn["window_ids"])
    sup_frames: set[tuple[str, int]] = set()
    sup_win_keys: set[tuple[str, int, int]] = set()
    for jp in (
        SUP / "screened_windows.jsonl",
        SUP / "round2/mined_windows.jsonl",
        SUP / "round3/civilian_windows.jsonl",
        SUP / "round4/mined_candidates.jsonl",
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
            stem_cf = re.sub(r"^(loc_|malta_)", "", pt_path.stem).casefold()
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

    # Cap every canonical group to <= 15% of total SSL windows (deterministic)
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

    return {
        "x": x_ssl,
        "groups": g_ssl,
        "shas": s_ssl,
        "raw_total_before_cap": len(xs),
        "unique_groups": len(grp_cnt),
        "max_group_share": round(max_share, 5),
        "stats": dict(stats),
    }


def pretrain_ssl_encoder(
    ssl_pool: dict,
    *,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 2e-3,
    mask_rate: float = 0.40,
    seed: int = 42,
) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    x = ssl_pool["x"]
    groups = ssl_pool["groups"]
    uniq_g = sorted(set(groups))
    val_g = set(uniq_g[::10]) if len(uniq_g) >= 10 else {uniq_g[0]}
    is_val = torch.tensor([g in val_g for g in groups], dtype=torch.bool)
    x_tr = x[~is_val].to(device)
    x_va = x[is_val].to(device)

    model = WaterMotionStdKinTCN(
        feature_dim=32, hidden_dim=48, layers=2, kernel_size=3, dropout=0.40, num_classes=2, dilations=(1, 2)
    ).to(device)
    model.fit_feature_norm(x_tr)
    decoder = nn.Linear(48, 32).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(decoder.parameters()), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    center = x_tr.flatten(0, 1).mean(0)
    scale = x_tr.flatten(0, 1).std(0).clamp_min(0.02)

    def _loss(batch: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
        masked = torch.rand(batch.shape[:2], generator=gen, device=batch.device) < mask_rate
        masked[:, :2] = False
        masked[:, -1] = True
        obs = batch.masked_fill(masked.unsqueeze(-1), 0.0)
        seq, _ = model.encode(obs)
        tgt = (batch[masked] - center) / scale
        return F.smooth_l1_loss(decoder(seq)[masked], tgt)

    model.eval()
    with torch.inference_mode():
        rg = torch.Generator(device=device).manual_seed(486)
        init_loss = sum(len(b) * _loss(b, rg).item() for b in x_va.split(batch_size)) / max(len(x_va), 1)

    best_loss = float("inf")
    best_sd: dict | None = None
    val_curve: list[float] = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), device=device)
        for idx in perm.split(batch_size):
            opt.zero_grad(set_to_none=True)
            loss = _loss(x_tr[idx], None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(decoder.parameters()), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            rg = torch.Generator(device=device).manual_seed(486)
            vloss = sum(len(b) * _loss(b, rg).item() for b in x_va.split(batch_size)) / max(len(x_va), 1)
        val_curve.append(round(vloss, 5))
        if vloss < best_loss:
            best_loss = vloss
            best_sd = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if k.startswith(("projection.", "blocks.")) or k in ("feat_mean", "feat_std")
            }
        if ep in (1, 10, 20, epochs):
            print(f"  [SSL ep {ep:02d}/{epochs}] val_loss={vloss:.5f} (best={best_loss:.5f})", flush=True)

    ckpt = {
        "schema_version": "1.0",
        "architecture": "ssl_water_motion_std_kin_v5",
        "feature_dim": 32,
        "hidden_dim": 48,
        "layers": 2,
        "kernel_size": 3,
        "dropout": 0.40,
        "dilations": [1, 2],
        "state_dict": best_sd,
        "initial_val_loss": round(init_loss, 5),
        "best_val_loss": round(best_loss, 5),
        "train_windows": int(len(x_tr)),
        "val_windows": int(len(x_va)),
        "unique_groups": ssl_pool["unique_groups"],
        "max_group_share": ssl_pool["max_group_share"],
        "diagnostic_only": True,
    }
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    meta["val_curve_tail"] = val_curve[-5:]
    return ckpt, meta


def train_v5_member(
    x_tr: torch.Tensor,
    m_tr: torch.Tensor,
    y_tr: torch.Tensor,
    f_tr: torch.Tensor,
    *,
    ssl_ckpt: dict | None,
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

    x_d, m_d, y_d, f_d = x_tr.to(device), m_tr.to(device), y_tr.to(device), f_tr.to(device)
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
            # Light detector-jitter + dropped-frame augmentation on training only
            do_aug = torch.rand((len(bx),), generator=aug_gen, device=device) < 0.5
            if do_aug.any():
                noise = torch.randn((int(do_aug.sum()), 16, 31), generator=aug_gen, device=device) * 0.03
                bx[do_aug, :, :31] = bx[do_aug, :, :31] + noise
                # Randomly drop 1 intermediate frame (indices 2..13) on augmented samples
                drop_t = torch.randint(2, 14, (int(do_aug.sum()),), generator=aug_gen, device=device)
                bm_sub = bm[do_aug]
                bm_sub[torch.arange(len(bm_sub), device=device), drop_t] = False
                bm[do_aug] = bm_sub

            opt.zero_grad(set_to_none=True)
            wl, fl = model(bx, bm)
            loss_w = F.cross_entropy(wl, y_d[idx], weight=cw, label_smoothing=0.05)
            targets_f = f_d[idx].masked_fill(~bm, -100)
            loss_f = F.cross_entropy(fl.reshape(-1, 2), targets_f.reshape(-1), weight=cw, ignore_index=-100)
            loss = loss_w + 0.5 * loss_f
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def save_ensemble_ckpt(members: list[WaterMotionStdKinTCN], out_path: Path, branch: str,
                       all_groups: list[str], ssl_sha: str) -> None:
    member_shas = [state_dict_sha256(m.state_dict()) for m in members]
    ens = MotionEnsemble(members)
    ckpt = {
        "state_dict": {k: v.detach().cpu() for k, v in ens.state_dict().items()},
        "feature_profile": "local_flow_v1",
        "feature_dim": 32,
        "hidden_dim": 48,
        "layers": 2,
        "kernel_size": 3,
        "dropout": 0.40,
        "num_classes": 2,
        "dilations": [1, 2],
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
    }
    torch.save(ckpt, out_path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    prot_groups = set(load_blocked_groups()) | set(prot["group"])
    prot_vids = set(prot["video"])
    diag_shas = {r["video_sha256"].lower() for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    prot_shas = {h.lower() for h in prot["hash"]} | diag_shas

    # 1. Build clean SSL pool & pretrain encoder
    print("=== Stage 1: Building clean SSL motion window pool ===", flush=True)
    ssl_pool = build_clean_ssl_pool(prot_groups, prot_vids, prot_shas)
    print(
        f"SSL pool: {len(ssl_pool['x'])} windows (raw={ssl_pool['raw_total_before_cap']}), "
        f"{ssl_pool['unique_groups']} groups, max_share={ssl_pool['max_group_share']:.4f}, stats={ssl_pool['stats']}",
        flush=True,
    )

    print("=== Stage 2: Masked-motion SSL pretraining ===", flush=True)
    ssl_ckpt, ssl_meta = pretrain_ssl_encoder(ssl_pool, device=device, epochs=30, batch_size=128, lr=2e-3, seed=42)
    ssl_path = OUT / "ssl_encoder_v5.pth"
    torch.save(ssl_ckpt, ssl_path)
    ssl_sha = file_sha256(ssl_path)

    # 2. Apples-to-apples 5-fold group-OOF on identical R1-R4 folds to dual_v4
    print("=== Stage 3: 5-fold Group-OOF (V5a scratch 3-seed vs V5b SSL 3-seed) ===", flush=True)
    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    manifold = build_purified_normal_manifold(tcn_data, prot_groups, prot_shas)

    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long()
    f_all = tcn_data["frames"].long()
    x_sem_all = sem_data["X"].float().numpy()
    groups_all = list(tcn_data["groups"])
    y_np = y_all.numpy()

    folds = assign_balanced_folds(groups_all, y_np, n_folds=5)
    n = len(y_np)
    d_v5a_oof = np.zeros(n, dtype=np.float32)
    d_v5b_oof = np.zeros(n, dtype=np.float32)
    d_sem_oof = np.zeros(n, dtype=np.float32)
    anom_q95_oof = np.zeros(n, dtype=np.float32)
    low_m_oof = np.zeros(n, dtype=bool)

    for k in range(5):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        va_groups = {groups_all[i] for i in va_idx}

        # V5a: scratch 3-seed
        l_a = []
        for sd in SEEDS:
            m = train_v5_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], ssl_ckpt=None, seed=sd + k, device=device)
            with torch.no_grad():
                wl, _ = m(x_all[va_idx].to(device), m_all[va_idx].to(device))
                l_a.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_v5a_oof[va_idx] = np.mean(l_a, axis=0)

        # V5b: SSL 3-seed
        l_b = []
        for sd in SEEDS:
            m = train_v5_member(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], ssl_ckpt=ssl_ckpt, seed=sd + k, device=device)
            with torch.no_grad():
                wl, _ = m(x_all[va_idx].to(device), m_all[va_idx].to(device))
                l_b.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
        d_v5b_oof[va_idx] = np.mean(l_b, axis=0)

        # Reuse identical normality q95 + semantic head
        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in va_groups]
        n_model = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        n_model.fit_normal_manifold(manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3, seed=42 + k, device=device, center_quantile=0.85)
        s85 = n_model.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
        low_m_oof[va_idx] = s85["low_motion"].cpu().numpy()
        c85 = float(n_model.score_center.item())
        sc = float(n_model.score_scale.item())
        c95 = float(torch.quantile(n_model.score(manifold["x"][man_keep].to(device))["raw_score"], 0.95).item())
        for idx_i, a_old in zip(va_idx, s85["anomaly"].cpu().numpy(), strict=True):
            anom_q95_oof[idx_i] = _sigmoid(((c85 + sc * _clamp_logit(a_old)) - c95) / max(sc, 0.5))

        s_model = fit_semantic_head(x_sem_all[tr_idx], y_np[tr_idx])
        with torch.no_grad():
            sl, _ = s_model(torch.from_numpy(x_sem_all[va_idx]).unsqueeze(1))
            d_sem_oof[va_idx] = (sl[:, 1] - sl[:, 0]).numpy()
        print(f"  [OOF fold {k+1}/5] done", flush=True)

    # Fit OOF-only Platt calibration for V5b & semantic
    platt_v5b = fit_balanced_platt(d_v5b_oof, y_np)
    platt_sem = fit_balanced_platt(d_sem_oof, y_np)

    def _oof_pack(d_mot: np.ndarray, a_m: float, b_m: float, a_s: float, b_s: float, cv: CrossVerifyPolicy | None) -> dict:
        pm = np.array([_sigmoid(a_m * x + b_m) for x in d_mot], dtype=np.float32)
        ps = np.array([_sigmoid(a_s * x + b_s) for x in d_sem_oof], dtype=np.float32)
        pm_cv = np.array([
            cross_verify_motion(float(p), float(sa), yellow=0.60, low_motion=bool(lm), cv=cv)["effective_risk"]
            for p, sa, lm in zip(pm, anom_q95_oof, low_m_oof)
        ], dtype=np.float32)
        pj = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(pm_cv, ps)], dtype=np.float32)
        return {"motion": binary_metrics(y_np, pm_cv), "joint": binary_metrics(y_np, pj)}

    cv_q95 = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=0.95, normal_damping=0.55, passive_guard=True)
    cv_veto = CrossVerifyPolicy(anomaly_confirm=0.55, anomaly_veto=0.35, anomaly_unknown_yellow=1.0, normal_damping=0.55, passive_guard=True)
    oof_comp = {
        "V5a_scratch_3seed_C0_A0": _oof_pack(d_v5a_oof, 1.0, 0.0, 1.0, 0.0, None),
        "V5b_ssl_3seed_C0_A0": _oof_pack(d_v5b_oof, 1.0, 0.0, 1.0, 0.0, None),
        "V5b_ssl_3seed_C0_A3_q95": _oof_pack(d_v5b_oof, 1.0, 0.0, 1.0, 0.0, cv_q95),
        "V5b_ssl_3seed_C1_A0": _oof_pack(d_v5b_oof, platt_v5b[0], platt_v5b[1], platt_sem[0], platt_sem[1], None),
        "V5b_ssl_3seed_C1_A3_q95": _oof_pack(d_v5b_oof, platt_v5b[0], platt_v5b[1], platt_sem[0], platt_sem[1], cv_q95),
    }
    print("OOF V5b C0_A0 motion AUC=", oof_comp["V5b_ssl_3seed_C0_A0"]["motion"]["roc_auc"],
          "joint AUC=", oof_comp["V5b_ssl_3seed_C0_A0"]["joint"]["roc_auc"],
          "V5a scratch motion AUC=", oof_comp["V5a_scratch_3seed_C0_A0"]["motion"]["roc_auc"], flush=True)

    # 3. Train & save full clean 3-seed MotionEnsemble (V5b)
    print("=== Stage 4: Training full 3-seed MotionEnsemble (V5b SSL) ===", flush=True)
    full_members = [
        train_v5_member(x_all, m_all, y_all, f_all, ssl_ckpt=ssl_ckpt, seed=sd, device=device)
        for sd in SEEDS
    ]
    surf_p = OUT / "motion_tcn_v5_surface.pth"
    aer_p = OUT / "motion_tcn_v5_aerial.pth"
    save_ensemble_ckpt(full_members, surf_p, "surface", groups_all, ssl_sha)
    save_ensemble_ckpt(full_members, aer_p, "aerial", groups_all, ssl_sha)
    # Self-check load_tcn_checkpoint contract
    chk_m, _ = load_tcn_checkpoint(surf_p, device="cpu")
    assert isinstance(chk_m, MotionEnsemble) and len(chk_m.members) == 3
    del full_members, chk_m
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # 4. End-to-end 23-segment historical regression (reusing semantic_v4.cache.json & normality_v4.pth)
    print("=== Stage 5: 23-segment historical regression (Motion V5 + Semantic V4 + Normality V4) ===", flush=True)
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
        OUT / "motion_v5.cache.json",
        "motion_v5",
        items,
        dict(
            detector_weights=MOTION_DET,
            temporal_weights=surf_p,
            aerial_weights=aer_p,
            normality_weights=V4_OUT / "normality_v4.pth",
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
    m_orig = m_cache["rows"]
    s_orig = json.loads((V4_OUT / "semantic_v4.cache.json").read_text(encoding="utf-8"))["rows"]

    # Parity check against cached raw temperatures (V5=1.0, V4 semantic=2.50)
    diff_m = check_parity(m_orig, recalibrate_evidence(m_orig, t_old=1.0, a_new=1.0, b_new=0.0, is_motion=True))
    diff_s = check_parity(s_orig, recalibrate_evidence(s_orig, t_old=2.50, a_new=1.0 / 2.50, b_new=0.0, is_motion=False))
    print(f"Parity check max_abs_diff: motion_v5={diff_m:.2e}, semantic_v4={diff_s:.2e}", flush=True)
    if max(diff_m, diff_s) >= 5e-4:
        raise RuntimeError(f"Parity check failed: motion={diff_m}, semantic={diff_s}")

    # Load q85 -> q95 recenter from normality_v4.pth
    full_norm, _ = load_normality_checkpoint(V4_OUT / "normality_v4.pth", device=device)
    full_c85 = float(full_norm.score_center.item())
    full_scale = float(full_norm.score_scale.item())
    full_c95 = float(torch.quantile(full_norm.score(manifold["x"].to(device))["raw_score"], 0.95).item())

    policy = DualPolicy()
    cal_cfgs = {
        "C0_raw_T1": {"m": (1.0, 0.0), "s": (1.0, 0.0)},
        "C1_balanced_platt": {"m": platt_v5b, "s": platt_sem},
    }
    arms = {
        "A0_no_cv": {"use_q95": False, "cv": None},
        "A1_veto_only": {"use_q95": False, "cv": cv_veto},
        "A3_q95_strict_unknown": {"use_q95": True, "cv": cv_q95},
    }

    reg_results = {}
    for c_name, cc in cal_cfgs.items():
        am, bm = cc["m"]
        as_, bs = cc["s"]
        m_85 = recalibrate_evidence(m_orig, t_old=1.0, a_new=am, b_new=bm, is_motion=True)
        m_95 = recalibrate_evidence(
            m_orig, t_old=1.0, a_new=am, b_new=bm, is_motion=True,
            anom_center_old=full_c85, anom_center_new=full_c95, anom_scale=full_scale,
        )
        s_reg = recalibrate_evidence(s_orig, t_old=2.50, a_new=as_, b_new=bs, is_motion=False)
        for a_name, ac in arms.items():
            cv = ac["cv"]
            mr = m_95 if ac["use_q95"] else m_85
            eval_rows = []
            quad_counts = Counter()
            for a, b in zip(mr, s_reg, strict=True):
                meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
                m_res = decide(associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
                s_res = decide(associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy, semantic_internal=True, vessel_context=True)
                g_res = decide(associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
                if cv is not None:
                    for o in g_res["observations"]:
                        quad_counts[o.get("cv_quadrant", "none")] += 1
                meta["motion_result"] = m_res
                meta["semantic_result"] = s_res
                meta["graded"] = g_res
                eval_rows.append(meta)
            sc = score_dual_predictions({"rows": eval_rows}, labels)
            key = f"{c_name} / {a_name}"
            reg_results[key] = {
                "motion": compact_branch(sc["motion_result"]),
                "semantic": compact_branch(sc["semantic_result"]),
                "graded": compact_branch(sc["graded"]),
                "cv_quadrant_counts": dict(quad_counts),
            }

    v4_ab = json.loads((V4_OUT / "ablation_report.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "thresholds_tuned_on_regression": False,
        "parity_max_abs_diff": {"motion_v5": diff_m, "semantic_v4": diff_s},
        "ssl_pretraining": ssl_meta,
        "ssl_pool_stats": ssl_pool["stats"],
        "calibrations_oof_only": {"V5b_platt": list(platt_v5b), "semantic_platt": list(platt_sem)},
        "oof_comparison": oof_comp,
        "v4_reference_oof_C_prev_A0": v4_ab["results"]["C_prev_unweighted"]["A0_no_cv"],
        "v4_reference_oof_C1_A0": v4_ab["results"]["C1_balanced_platt"]["A0_no_cv"],
        "dual_v2_baseline": v4_ab["dual_v2_baseline"],
        "regression_23seg_v5": reg_results,
        "runtime": {"motion_v5_seconds": m_cache["seconds"], "motion_v5_peak_bytes": m_cache["peak_bytes"]},
    }
    (OUT / "experiment_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print("\n=== 23-SEGMENT REGRESSION SUMMARY (V5 SSL+3seed, fixed DualPolicy, NO tuning) ===")
    bv2 = report["dual_v2_baseline"]
    print(f"{'dual_v2_baseline':44s} | Y {bv2['yellow']['hits']}/9 FA={bv2['yellow']['false_alerts']:3d} ({bv2['yellow']['false_per_minute']:5.2f}/m) | R {bv2['red']['hits']}/9 FA={bv2['red']['false_alerts']:2d} ({bv2['red']['false_per_minute']:4.2f}/m)")
    for k, r in reg_results.items():
        g = r["graded"]
        sup_c = r["cv_quadrant_counts"].get("normal_swim_suppressed", 0)
        unk_c = r["cv_quadrant_counts"].get("unknown_anomaly_review", 0)
        print(
            f"{k:44s} | Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | "
            f"R {g['red']['hits']}/9 FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m) | "
            f"sup={sup_c:4d} unk={unk_c:4d}"
        )


if __name__ == "__main__":
    main()
