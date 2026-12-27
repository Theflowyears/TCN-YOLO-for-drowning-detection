"""IEEE TIM Phase 2: External Motion & Video SOTA Baselines on EXACT R1-R8 Balanced-1208 5-Fold Group-OOF.

Strictly identical protocol across all methods:
  - Same balanced splits: outputs/experiments/dual_v3/supervised_v4/r1_r8_balanced_splits.json
  - Same group weighting: compute_group_weights(..., mode="inv_sqrt", max_weight=4.0)
  - Same continuous LBFGS OOF Platt calibration (fit_continuous_platt)
  - Same 4 water-condition subsets & 2,000x paired Group-Bootstrap 95% CI

Group A (Motion 32-d [16, 32], 3 seeds {42, 123, 2026}):
  - MLP-Flat (non-temporal ablation)
  - BiLSTM-2L
  - GRU-2L (causal)
  - 1D-ResNet (dilation=1)
  - Transformer-Encoder (2L, 4H, causal mask)
  - Vanilla-TCN (single-scale dilations=(1,1,1))
  - Reference: Ours Multi-Scale Causal TCN (V10) from oof_report.json

Group B (Frozen Kinetics-400 Video Backbones + L2-norm group-weighted linear head):
  - Single-component ablations from semantic_video_2048d.pt:
      Swin3D-T (2.2x@160), Swin3D-T (1.65x@112), R2Plus1D-18 (2.2x@112)
  - External SOTA backbones (resumable per-video caches under sota_caches/):
      R3D-18 (112x112, 512-d)
      MC3-18 (112x112, 512-d)
      S3D (224x224, 1024-d)
      MViT-v2-S (224x224, 768-d)

Writes outputs/experiments/dual_v10/tim_paper/phase2_sota_report.json.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile as thop_profile
from torchvision.models.video import (
    MC3_18_Weights,
    MViT_V2_S_Weights,
    R3D_18_Weights,
    S3D_Weights,
    mc3_18,
    mvit_v2_s,
    r3d_18,
    s3d,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.temporal.video_clip import crop_square_rgb
from drone_rescue.training.group_balance import compute_group_weights
from scripts.v10_train_and_ablate import infer_water_condition_v10
from scripts.v4_oof_calibration_and_ablation import _sigmoid
from scripts.v4_train_and_eval_cross_verify import SUP, binary_metrics
from scripts.v5_ssl_pretrain_and_ensemble import SEEDS
from scripts.v7_train_and_ablate import group_macro_metrics, paired_group_bootstrap_ci
from scripts.v8_multi_water_retrain import fit_semantic_l2norm_weighted, train_v8_member
from scripts.v9_train_and_ablate import fit_continuous_platt

OUT_DIR = ROOT / "outputs/experiments/dual_v10/tim_paper"
SOTA_CACHE = OUT_DIR / "sota_caches"
V10_OOF = ROOT / "outputs/experiments/dual_v10/oof_report.json"


# =========================================================================
# GROUP A: Motion Sequence Baseline Architectures (32-d [B, 16, 32])
# =========================================================================
class _FeatNormBase(nn.Module):
    def __init__(self, feature_dim: int = 32) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("std", torch.ones(feature_dim))

    def fit_feature_norm(self, x: torch.Tensor, mask: torch.Tensor) -> None:
        vals = x[mask]
        if vals.numel() == 0:
            return
        self.mean.copy_(vals.mean(dim=0))
        self.std.copy_(vals.std(dim=0, unbiased=False).clamp_min(1e-4))

    def _norm(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).masked_fill(~mask.unsqueeze(-1), 0.0)


def _masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.unsqueeze(-1).to(h.dtype)
    return (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


class MLPFlatBaseline(_FeatNormBase):
    def __init__(self, feature_dim: int = 32, hidden_dim: int = 64, dropout: float = 0.35) -> None:
        super().__init__(feature_dim)
        self.net = nn.Sequential(
            nn.Linear(feature_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        xn = self._norm(x, mask)
        m_mean = _masked_mean(xn, mask)
        m_var = _masked_mean((xn - m_mean.unsqueeze(1)) ** 2, mask).clamp_min(0.0).sqrt()
        m_max = xn.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
        m_max = torch.where(mask.any(dim=1, keepdim=True), m_max, torch.zeros_like(m_max))
        wl = self.net(torch.cat([m_mean, m_var, m_max], dim=-1))
        return wl, wl.unsqueeze(1).expand(-1, x.shape[1], -1)


class BiLSTMBaseline(_FeatNormBase):
    def __init__(self, feature_dim: int = 32, hidden_dim: int = 64, layers: int = 2, dropout: float = 0.35) -> None:
        super().__init__(feature_dim)
        self.proj = nn.Linear(feature_dim, hidden_dim)
        self.rnn = nn.LSTM(hidden_dim, hidden_dim, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, 2))

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        h, _ = self.rnn(F.gelu(self.proj(self._norm(x, mask))))
        fl = self.head(h)
        wl = self.head(_masked_mean(h, mask))
        return wl, fl


class GRUBaseline(_FeatNormBase):
    def __init__(self, feature_dim: int = 32, hidden_dim: int = 64, layers: int = 2, dropout: float = 0.35) -> None:
        super().__init__(feature_dim)
        self.proj = nn.Linear(feature_dim, hidden_dim)
        self.rnn = nn.GRU(hidden_dim, hidden_dim, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 2))

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        h, _ = self.rnn(F.gelu(self.proj(self._norm(x, mask))))
        fl = self.head(h)
        last_idx = (mask.long() * torch.arange(mask.shape[1], device=x.device)).amax(dim=1)
        last_h = h[torch.arange(h.shape[0], device=x.device), last_idx]
        wl = self.head(0.5 * last_h + 0.5 * _masked_mean(h, mask))
        return wl, fl


class _ResBlock1D(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(dim, dim, 3, padding=1)
        self.c2 = nn.Conv1d(dim, dim, 3, padding=1)
        self.n1 = nn.BatchNorm1d(dim)
        self.n2 = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.n2(self.c2(h))
        return F.gelu(x + h)


class ResNet1DBaseline(_FeatNormBase):
    def __init__(self, feature_dim: int = 32, hidden_dim: int = 64, blocks: int = 3, dropout: float = 0.35) -> None:
        super().__init__(feature_dim)
        self.stem = nn.Conv1d(feature_dim, hidden_dim, 1)
        self.blocks = nn.Sequential(*[_ResBlock1D(hidden_dim, dropout) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 2))

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        h = self.blocks(self.stem(self._norm(x, mask).transpose(1, 2))).transpose(1, 2)
        return self.head(_masked_mean(h, mask)), self.head(h)


class TransformerCausalBaseline(_FeatNormBase):
    def __init__(self, feature_dim: int = 32, d_model: int = 64, nhead: int = 4, layers: int = 2, dropout: float = 0.35, max_len: int = 32) -> None:
        super().__init__(feature_dim)
        self.proj = nn.Linear(feature_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 2))

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        t = x.shape[1]
        h = self.proj(self._norm(x, mask)) + self.pos[:, :t, :]
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.enc(h, mask=causal)
        last_idx = (mask.long() * torch.arange(t, device=x.device)).amax(dim=1)
        last_h = h[torch.arange(h.shape[0], device=x.device), last_idx]
        return self.head(0.5 * last_h + 0.5 * _masked_mean(h, mask)), self.head(h)


def _train_motion_baseline(model_fn, x_tr, m_tr, y_tr, f_tr, sw_tr, *, seed: int, device: torch.device, epochs: int = 35, batch_size: int = 64, lr: float = 2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_fn().to(device)
    x_d, m_d, y_d, f_d, sw_d = x_tr.to(device), m_tr.to(device), y_tr.to(device), f_tr.to(device), sw_tr.to(device)
    model.fit_feature_norm(x_d, m_d)
    pos_n = int((y_tr == 1).sum().item())
    neg_n = int((y_tr == 0).sum().item())
    cw = torch.tensor([1.0, min(4.0, max(1.0, neg_n / max(pos_n, 1)))], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = len(x_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_d[idx].clone()
            mb = m_d[idx]
            # Match light gaussian jitter used in train_v8_member
            xb = xb + (0.01 * torch.randn_like(xb)).masked_fill(~mb.unsqueeze(-1), 0.0)
            opt.zero_grad(set_to_none=True)
            wl, fl = model(xb, mb)
            lw = (F.cross_entropy(wl, y_d[idx], weight=cw, reduction="none", label_smoothing=0.05) * sw_d[idx]).mean()
            tf = f_d[idx].masked_fill(~mb, -100)
            lf = F.cross_entropy(fl.reshape(-1, 2), tf.reshape(-1), weight=cw, ignore_index=-100)
            (lw + 0.5 * lf).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    return model.eval()


# =========================================================================
# GROUP B: External Frozen Kinetics-400 Video Backbones
# =========================================================================
def _build_window_lookup() -> dict[str, dict]:
    lookup = {}
    for p in sorted(SUP.rglob("*.jsonl")):
        if p.stat().st_size > 100_000_000:
            continue
        lines = p.read_text(encoding="utf-8-sig").splitlines()
        if not lines:
            continue
        try:
            r0 = json.loads(lines[0])
        except Exception:
            continue
        if "window_id" in r0 and "video_path" in r0 and "frames" in r0 and "boxes" in r0:
            for ln in lines:
                if not ln.strip():
                    continue
                rr = json.loads(ln)
                lookup[rr["window_id"]] = rr
    return lookup


def _load_video_backbone(name: str, device: torch.device):
    if name == "r3d_18":
        m = r3d_18(weights=R3D_18_Weights.KINETICS400_V1).to(device).eval()
        hook_mod, size, dim = m.fc, 112, 512
        mean, std = [0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989]
    elif name == "mc3_18":
        m = mc3_18(weights=MC3_18_Weights.KINETICS400_V1).to(device).eval()
        hook_mod, size, dim = m.fc, 112, 512
        mean, std = [0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989]
    elif name == "s3d":
        m = s3d(weights=S3D_Weights.KINETICS400_V1).to(device).eval()
        hook_mod, size, dim = m.classifier, 224, 1024
        mean, std = [0.43216, 0.394666, 0.37645], [0.22803, 0.22145, 0.216989]
    elif name == "mvit_v2_s":
        m = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1).to(device).eval()
        hook_mod, size, dim = m.head, 224, 768
        mean, std = [0.45, 0.45, 0.45], [0.225, 0.225, 0.225]
    else:
        raise ValueError(f"Unknown backbone: {name}")
    for p in m.parameters():
        p.requires_grad_(False)
    buf: list[torch.Tensor] = []

    def _hk(_mod, inp, _out):
        t = inp[0].detach()
        if t.ndim > 2:
            t = t.flatten(1)
        buf.append(t)

    hook_mod.register_forward_hook(_hk)
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1, 1)
    return m, buf, size, dim, mean_t, std_t


def _extract_backbone_features(name: str, wids: list[str], lookup: dict[str, dict], device: torch.device, micro_batch: int = 2) -> tuple[np.ndarray, dict]:
    bdir = SOTA_CACHE / name
    bdir.mkdir(parents=True, exist_ok=True)
    by_sha: dict[str, list[tuple[int, str, dict]]] = defaultdict(list)
    for i, wid in enumerate(wids):
        rec = lookup[wid]
        by_sha[rec["sha256"]].append((i, wid, rec))

    # Fast check if all cached
    missing_shas = []
    for sha, entries in by_sha.items():
        cp = bdir / f"{sha[:16]}.pt"
        if cp.is_file():
            d = torch.load(cp, map_location="cpu", weights_only=False)
            if all(wid in d for _, wid, _ in entries):
                continue
        missing_shas.append(sha)

    model = None
    buf = size = dim = mean_t = std_t = None
    complexity = {}
    if missing_shas:
        print(f"  [video:{name}] loading pretrained weights & extracting {len(missing_shas)} videos...", flush=True)
        model, buf, size, dim, mean_t, std_t = _load_video_backbone(name, device)
        dummy = torch.randn(1, 3, 16, size, size, device=device)
        params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
        try:
            macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
            gflops = round(2.0 * float(macs) / 1e9, 3)
        except Exception:
            gflops = None
        complexity = {"params_M": params_m, "gflops_16f": gflops, "input_size": size, "embed_dim": dim}
        del dummy

        t_b0 = time.monotonic()
        for vi, sha in enumerate(missing_shas):
            entries = by_sha[sha]
            cp = bdir / f"{sha[:16]}.pt"
            cached = torch.load(cp, map_location="cpu", weights_only=False) if cp.is_file() else {}
            todo = [(i, wid, rec) for i, wid, rec in entries if wid not in cached]
            if not todo:
                continue
            vpath = todo[0][2]["video_path"]
            needed = sorted({int(fi) for _, _, rec in todo for fi in rec["frames"]})
            cap = cv2.VideoCapture(vpath)
            decoded: dict[int, np.ndarray] = {}
            try:
                last = -1
                for fi in needed:
                    if last < 0 or fi - last > 60:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    else:
                        for _ in range(last + 1, fi):
                            cap.grab()
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        decoded[fi] = frame
                    last = fi
            finally:
                cap.release()

            clips_arr, clip_wids = [], []

            def _flush():
                if not clip_wids:
                    return
                arr = np.stack(clips_arr, axis=0)
                xt = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 4, 1, 2, 3) / 255.0
                xt = (xt - mean_t) / std_t
                buf.clear()
                with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    _ = model(xt)
                emb = buf.pop().float()
                if emb.shape[1] != dim:
                    raise RuntimeError(f"{name} expected dim {dim}, got {emb.shape}")
                emb = (emb / emb.norm(dim=1, keepdim=True).clamp_min(1e-6)).cpu()
                for cw, ev in zip(clip_wids, emb, strict=True):
                    cached[cw] = ev
                clips_arr.clear()
                clip_wids.clear()

            for _, wid, rec in todo:
                seq = []
                last_crop = np.zeros((size, size, 3), dtype=np.uint8)
                for fi, box in zip(rec["frames"], rec["boxes"]):
                    fr = decoded.get(int(fi))
                    c = crop_square_rgb(fr, box, scale=2.2, out_size=size) if fr is not None else None
                    if c is not None:
                        last_crop = c
                        seq.append(c)
                    else:
                        seq.append(last_crop)
                if len(seq) < 16:
                    seq = [seq[0]] * (16 - len(seq)) + seq
                elif len(seq) > 16:
                    seq = seq[-16:]
                clips_arr.append(np.stack(seq, axis=0))
                clip_wids.append(wid)
                if len(clips_arr) >= micro_batch:
                    _flush()
            _flush()
            torch.save(cached, cp)
            if (vi + 1) % 20 == 0 or vi + 1 == len(missing_shas):
                print(f"    [{name}] {vi+1}/{len(missing_shas)} videos cached ({time.monotonic()-t_b0:.1f}s)", flush=True)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Load complexity if skipped
    meta_p = bdir / "_meta.json"
    if complexity:
        meta_p.write_text(json.dumps(complexity, indent=2), encoding="utf-8")
    elif meta_p.is_file():
        complexity = json.loads(meta_p.read_text(encoding="utf-8"))

    # Group load once per video
    loaded_by_sha = {sha: torch.load(bdir / f"{sha[:16]}.pt", map_location="cpu", weights_only=False) for sha in by_sha}
    X = torch.stack([loaded_by_sha[lookup[w]["sha256"]][w].float() for w in wids], dim=0).numpy()
    return X, complexity


def _fit_l2norm_linear_weighted_anydim(x_tr: np.ndarray, y_tr: np.ndarray, sw_tr: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact dimension-agnostic mirror of fit_semantic_l2norm_weighted."""
    norms = np.maximum(np.linalg.norm(x_tr, axis=1, keepdims=True), 1e-6).astype(np.float32)
    xn = x_tr / norms
    mu = xn.mean(axis=0).astype(np.float32)
    sd = np.maximum(xn.std(axis=0), 1e-4).astype(np.float32)
    z = torch.from_numpy(((xn - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    swt = torch.from_numpy(sw_tr.astype(np.float32))
    pos_w = torch.tensor(float(min(4.0, max(1.0, int((y_tr == 0).sum()) / max(int((y_tr == 1).sum()), 1)))), dtype=torch.float32)
    torch.manual_seed(42)
    lin = nn.Linear(int(x_tr.shape[1]), 1)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    opt = torch.optim.LBFGS(lin.parameters(), lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = lin(z).squeeze(-1)
        bce = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_w, reduction="none")
        loss = (bce * swt).sum() / swt.sum().clamp_min(1e-6) + 0.05 * (lin.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    mean_norm = float(norms.mean())
    with torch.no_grad():
        w_scaled = (lin.weight.squeeze(0) / torch.from_numpy(sd * mean_norm)).numpy().astype(np.float32)
        b_scaled = float((lin.bias - (lin.weight.squeeze(0) * torch.from_numpy(mu / sd)).sum()).item())
    return w_scaled, b_scaled


def _eval_linear_oof(X: np.ndarray, y_np: np.ndarray, groups_all: list[str], water_all: list[str], sel_idx: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, dict]:
    d = np.zeros(len(y_np), dtype=np.float32)
    for k in range(5):
        va = np.where(folds == k)[0]
        tr = np.array([i for i in sel_idx if folds[i] != k], dtype=np.int64)
        sw = np.array(compute_group_weights([groups_all[i] for i in tr], mode="inv_sqrt", max_weight=4.0), dtype=np.float32)
        w_sc, b_sc = _fit_l2norm_linear_weighted_anydim(X[tr], y_np[tr], sw)
        d[va] = X[va] @ w_sc + b_sc
    platt = fit_continuous_platt(d[sel_idx], y_np[sel_idx], a_lo=0.75, a_hi=2.5, reg=0.05)
    p = np.vectorize(_sigmoid)(platt[0] * d + platt[1]).astype(np.float32)
    return p, _pack_oof_metrics(p, y_np, groups_all, water_all, sel_idx, list(platt))


def _pack_oof_metrics(p: np.ndarray, y_np: np.ndarray, groups_all: list[str], water_all: list[str], sel_idx: np.ndarray, platt: list[float]) -> dict:
    m_bal = binary_metrics(y_np[sel_idx], p[sel_idx])
    gm = group_macro_metrics(y_np, p, groups_all, thr=0.50)
    by_w = {}
    for wc in sorted(set(water_all)):
        msk = np.array([w == wc for w in water_all])
        if y_np[msk].min() == y_np[msk].max():
            continue
        mw = binary_metrics(y_np[msk], p[msk])
        by_w[wc] = {"auroc": mw["roc_auc"], "bal_acc": mw["thr_50"]["balanced_accuracy"], "fpr": mw["thr_50"]["fpr"], "f1": mw["thr_50"]["f1"]}
    return {
        "platt": platt,
        "auroc": m_bal["roc_auc"],
        "bal_acc": m_bal["thr_50"]["balanced_accuracy"],
        "recall": m_bal["thr_50"]["recall"],
        "fpr": m_bal["thr_50"]["fpr"],
        "f1": m_bal["thr_50"]["f1"],
        "group_macro_bal_acc": gm["group_macro_bal_acc"],
        "by_water": by_w,
    }


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SOTA_CACHE.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r8_balanced_splits.json").read_text(encoding="utf-8"))
    v10_oof = json.loads(V10_OOF.read_text(encoding="utf-8"))

    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long()
    f_all = tcn_data["frames"].long()
    y_np = y_all.numpy()
    groups_all = [str(g) for g in tcn_data["groups"]]
    views_all = [str(v) for v in tcn_data["views"]]
    water_all = [infer_water_condition_v10(g, v) for g, v in zip(groups_all, views_all)]
    wids = list(tcn_data["window_ids"])
    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    bal_groups = [groups_all[i] for i in sel_idx]
    fog = splits["fold_of_group"]
    folds = np.array([int(fog[g]) for g in groups_all], dtype=np.int64)

    # =========================================================================
    # 1. GROUP A: Motion Sequence Baselines (resumable cache)
    # =========================================================================
    print("=== Phase 2A: Motion Sequence Baselines (5-fold Group-OOF, 3 seeds) ===", flush=True)
    p2a_cache = SOTA_CACHE / "phase2a_motion.json"
    p2a_probs_cache = SOTA_CACHE / "phase2a_motion_probs.npz"
    if p2a_cache.is_file() and p2a_probs_cache.is_file():
        motion_results = json.loads(p2a_cache.read_text(encoding="utf-8"))
        npz = np.load(p2a_probs_cache)
        motion_probs = {k: npz[k] for k in npz.files}
        print(f"  [cache hit] loaded {len(motion_results)} motion baselines", flush=True)
    else:
        motion_defs = {
            "MLP_Flat": lambda: MLPFlatBaseline(32, 64, 0.35),
            "BiLSTM_2L": lambda: BiLSTMBaseline(32, 64, 2, 0.35),
            "GRU_2L_causal": lambda: GRUBaseline(32, 64, 2, 0.35),
            "ResNet1D_3B": lambda: ResNet1DBaseline(32, 64, 3, 0.35),
            "Transformer_2L_causal": lambda: TransformerCausalBaseline(32, 64, 4, 2, 0.35, max_len=32),
        }
        motion_probs = {}
        motion_results = {}
        for mname, fn in motion_defs.items():
            d_m = np.zeros(len(y_np), dtype=np.float32)
            for k in range(5):
                va = np.where(folds == k)[0]
                tr = np.array([i for i in sel_idx if folds[i] != k], dtype=np.int64)
                sw = torch.from_numpy(np.array(compute_group_weights([groups_all[i] for i in tr], mode="inv_sqrt", max_weight=4.0), dtype=np.float32))
                preds_k = []
                for sd in SEEDS:
                    mod = _train_motion_baseline(fn, x_all[tr], m_all[tr], y_all[tr], f_all[tr], sw, seed=sd + k, device=device)
                    with torch.no_grad():
                        wl, _ = mod(x_all[va].to(device), m_all[va].to(device))
                        preds_k.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
                d_m[va] = np.mean(preds_k, axis=0)
            platt = fit_continuous_platt(d_m[sel_idx], y_np[sel_idx], a_lo=0.75, a_hi=2.5, reg=0.05)
            pm = np.vectorize(_sigmoid)(platt[0] * d_m + platt[1]).astype(np.float32)
            motion_probs[mname] = pm
            tmp = fn()
            p_k = round(sum(p.numel() for p in tmp.parameters()) / 1e3, 2)
            res = _pack_oof_metrics(pm, y_np, groups_all, water_all, sel_idx, list(platt))
            res["params_K"] = p_k
            motion_results[mname] = res
            print(f"  [{mname:22s}] AUC={res['auroc']:.4f} BalAcc={res['bal_acc']*100:5.2f}% FPR={res['fpr']*100:5.2f}% F1={res['f1']:.4f} | params={p_k}K", flush=True)

        # Vanilla single-scale TCN (dilations=(1,1,1))
        d_vtcn = np.zeros(len(y_np), dtype=np.float32)
        for k in range(5):
            va = np.where(folds == k)[0]
            tr = np.array([i for i in sel_idx if folds[i] != k], dtype=np.int64)
            sw = torch.from_numpy(np.array(compute_group_weights([groups_all[i] for i in tr], mode="inv_sqrt", max_weight=4.0), dtype=np.float32))
            pk = []
            for sd in SEEDS:
                mod = train_v8_member(x_all[tr], m_all[tr], y_all[tr], f_all[tr], sw, hidden_dim=64, layers=3, dilations=(1, 1, 1), ssl_ckpt=None, seed=sd + k, device=device)
                with torch.no_grad():
                    wl, _ = mod(x_all[va].to(device), m_all[va].to(device))
                    pk.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
            d_vtcn[va] = np.mean(pk, axis=0)
        platt_vt = fit_continuous_platt(d_vtcn[sel_idx], y_np[sel_idx], a_lo=0.75, a_hi=2.5, reg=0.05)
        p_vt = np.vectorize(_sigmoid)(platt_vt[0] * d_vtcn + platt_vt[1]).astype(np.float32)
        motion_probs["Vanilla_TCN_d111"] = p_vt
        motion_results["Vanilla_TCN_d111"] = _pack_oof_metrics(p_vt, y_np, groups_all, water_all, sel_idx, list(platt_vt))
        rvt = motion_results["Vanilla_TCN_d111"]
        print(f"  [{'Vanilla_TCN_d111':22s}] AUC={rvt['auroc']:.4f} BalAcc={rvt['bal_acc']*100:5.2f}% FPR={rvt['fpr']*100:5.2f}% F1={rvt['f1']:.4f}", flush=True)
        p2a_cache.write_text(json.dumps(motion_results, indent=2), encoding="utf-8")
        np.savez_compressed(p2a_probs_cache, **motion_probs)

    # =========================================================================
    # 2. GROUP B: Video Backbone Component Ablations + External SOTA Backbones
    # =========================================================================
    print("\n=== Phase 2B: Video Component Ablations ===", flush=True)
    video_results: dict[str, dict] = {}
    video_probs: dict[str, np.ndarray] = {}
    for label, key in [
        ("Swin3D_T_wide_22x", "X_sw22"),
        ("Swin3D_T_tight_165x", "X_sw16"),
        ("R2Plus1D_18_wide_22x", "X_r222"),
        ("Ours_DualScale_2048d", "X"),
    ]:
        Xv = sem_data[key].float().numpy()
        pv, rv = _eval_linear_oof(Xv, y_np, groups_all, water_all, sel_idx, folds)
        video_probs[label] = pv
        video_results[label] = rv
        print(f"  [{label:24s}] AUC={rv['auroc']:.4f} BalAcc={rv['bal_acc']*100:5.2f}% FPR={rv['fpr']*100:5.2f}% F1={rv['f1']:.4f}", flush=True)

    print("\n=== Phase 2C: External Kinetics-400 Video SOTA Backbones ===", flush=True)
    lookup = _build_window_lookup()
    assert all(w in lookup for w in wids), "Missing window metadata!"
    for bname in ("r3d_18", "mc3_18", "s3d", "mvit_v2_s"):
        try:
            Xb, comp = _extract_backbone_features(bname, wids, lookup, device, micro_batch=2)
            pb, rb = _eval_linear_oof(Xb, y_np, groups_all, water_all, sel_idx, folds)
            rb["complexity"] = comp
            video_probs[bname] = pb
            video_results[bname] = rb
            print(f"  [{bname:24s}] AUC={rb['auroc']:.4f} BalAcc={rb['bal_acc']*100:5.2f}% FPR={rb['fpr']*100:5.2f}% F1={rb['f1']:.4f} | comp={comp}", flush=True)
        except Exception as e:
            print(f"  [ERROR] {bname}: {e}", flush=True)
            video_results[bname] = {"error": str(e)}

    # Bootstrap comparisons vs strongest external baselines
    boot = {}
    ours_sem = video_probs["Ours_DualScale_2048d"]
    best_ext_vid = max((k for k in ("r3d_18", "mc3_18", "s3d", "mvit_v2_s") if k in video_probs), key=lambda k: video_results[k]["auroc"], default=None)
    if best_ext_vid:
        boot[f"ours_sem_minus_{best_ext_vid}"] = paired_group_bootstrap_ci(y_np[sel_idx], ours_sem[sel_idx], video_probs[best_ext_vid][sel_idx], bal_groups)
    best_ext_mot = max(motion_probs.keys(), key=lambda k: motion_results[k]["auroc"])
    boot[f"ours_sem_minus_{best_ext_mot}"] = paired_group_bootstrap_ci(y_np[sel_idx], ours_sem[sel_idx], motion_probs[best_ext_mot][sel_idx], bal_groups)
    for bname in ("r3d_18", "mc3_18", "s3d", "mvit_v2_s"):
        if bname in video_probs:
            boot[f"ci_{bname}"] = paired_group_bootstrap_ci(y_np[sel_idx], video_probs[bname][sel_idx], None, bal_groups)

    report = {
        "schema_version": "tim_phase2_sota_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "balanced_count": int(len(sel_idx)),
        "balanced_pos": int((y_np[sel_idx] == 1).sum()),
        "balanced_neg": int((y_np[sel_idx] == 0).sum()),
        "v10_reference": {
            "V10_TCN_cal": v10_oof["oof_balanced"]["V10_TCN_cal"],
            "V10_Semantic_cal": v10_oof["oof_balanced"]["V10_Semantic_cal"],
            "V10_Joint_water_adaptive_cal": v10_oof["oof_balanced"]["V10_Joint_water_adaptive_cal"],
            "V10_Joint_water_adaptive_q95cv": v10_oof["oof_balanced"]["V10_Joint_water_adaptive_q95cv"],
        },
        "motion_baselines": motion_results,
        "video_baselines": video_results,
        "best_external_motion": best_ext_mot,
        "best_external_video": best_ext_vid,
        "bootstrap_ci_95": boot,
        "runtime_seconds": round(time.monotonic() - t0, 2),
    }
    out_p = OUT_DIR / "phase2_sota_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved {out_p} in {report['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
