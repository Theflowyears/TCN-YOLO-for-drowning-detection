"""Causal Normal-Swimming Normality-Deviation scorer (`S_anomaly`) and passive low-motion guard.

Models the normal-swimming motion manifold strictly from normal-swimming / safe
trajectories (zero distress labels required). At inference time it outputs:
  - `anomaly` in `[0, 1]`: deviation from the normal-swimming manifold combining
    masked causal reconstruction error and ridge-regularized Mahalanobis distance
    in the pooled latent space;
  - `low_motion` (`BoolTensor[B]`) and `stillness` (`[0, 1]`): passive-floating
    safety guard so silent/motionless drowning is never blindly vetoed by low
    kinematic anomaly alone.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from drone_rescue.temporal.tcn import CausalGroupNorm, MaskedCausalConv1d, _pick_groups


def relative_kin_features(
    x: torch.Tensor, mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal relative-water transform matching ``WaterMotionKinTCN._kin_features``."""
    if x.shape[-1] not in (32, 108):
        raise ValueError("expected local flow (32) or multimodal (108) features")
    m = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if mask is None else mask.to(torch.bool)
    gap = x[..., 31].clamp(0, 12)
    sdx = x[..., 24] * gap * m.to(x.dtype)
    sdy = x[..., 25] * gap * m.to(x.dtype)
    net_d = torch.hypot(torch.cumsum(sdx, dim=1), torch.cumsum(sdy, dim=1))
    path_l = torch.cumsum(torch.hypot(sdx, sdy), dim=1)
    relative = x.clone()
    relative[..., 2] = x[..., 2] - x[..., 3]
    relative[..., 3] = torch.log1p(net_d * 20.0) / 3.0
    relative[..., 30] = net_d / (path_l + 0.01)
    relative[..., 31] = gap / 12.0
    return relative, m


def low_motion_indicator(
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    min_steps: int = 6,
    flow_thresh: float = 0.025,
    speed_thresh: float = 0.0030,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Detect sustained low-energy / calm-floating motion over valid frames.

    Uses wave-invariant body-vs-water excess optical flow ``ch 15`` (log1p excess
    inner flow / 2) and kinematic ``ch 26`` (speed), ignoring raw ``ch 8`` wave
    background flow so motionless face-down victims in choppy water remain guarded.
    Requires at least ``min_steps`` valid frames before flagging ``is_low_motion``.
    """
    m = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if mask is None else mask.to(torch.bool)
    counts = m.sum(dim=1)
    denom = counts.clamp_min(1).to(x.dtype)
    w = m.to(x.dtype)

    flow_excess = (x[..., 15].clamp_min(0.0) * w).sum(dim=1) / denom
    speed = (x[..., 26].clamp_min(0.0) * w).sum(dim=1) / denom

    flow_level = flow_excess
    # Normalized motion ratio: 0 = completely still, >= 1 = clearly active.
    norm_flow = (flow_level / max(flow_thresh, 1e-6)).clamp(0.0, 4.0)
    norm_speed = (speed / max(speed_thresh, 1e-6)).clamp(0.0, 4.0)
    energy = 0.5 * (norm_flow + norm_speed)
    stillness = (1.0 - energy).clamp(0.0, 1.0)
    stillness = torch.where(counts > 0, stillness, torch.zeros_like(stillness))

    is_low = (counts >= min_steps) & (flow_level <= flow_thresh) & (speed <= speed_thresh)
    return is_low, stillness


class _CausalAEBlock(nn.Module):
    """Causal masked residual Conv1d block using per-step CausalGroupNorm."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, num_groups: int) -> None:
        super().__init__()
        self.conv1 = MaskedCausalConv1d(channels, channels, kernel_size, dilation)
        self.norm1 = CausalGroupNorm(num_groups, channels)
        self.conv2 = MaskedCausalConv1d(channels, channels, kernel_size, dilation)
        self.norm2 = CausalGroupNorm(num_groups, channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m_f = mask.unsqueeze(1).to(x.dtype)
        residual = x
        h, mask = self.conv1(x, mask)
        h = self.act(self.norm1(h) * m_f)
        h, mask = self.conv2(h, mask)
        h = self.act(self.norm2(h) * m_f)
        return (h + residual) * m_f, mask


class NormalSwimAnomalyModel(nn.Module):
    """Causal masked temporal bottleneck autoencoder for normal-swimming deviation scoring."""

    def __init__(
        self,
        feature_dim: int = 32,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2),
        groups_target: int = 8,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(int(d) for d in dilations)
        groups = _pick_groups(hidden_dim, groups_target)

        self.in_proj = MaskedCausalConv1d(self.feature_dim, self.hidden_dim, kernel_size=1, dilation=1)
        self.enc_blocks = nn.ModuleList(
            [_CausalAEBlock(self.hidden_dim, self.kernel_size, d, groups) for d in self.dilations]
        )
        self.to_latent = MaskedCausalConv1d(self.hidden_dim, self.latent_dim, kernel_size=1, dilation=1)

        self.from_latent = MaskedCausalConv1d(self.latent_dim, self.hidden_dim, kernel_size=1, dilation=1)
        self.dec_blocks = nn.ModuleList(
            [_CausalAEBlock(self.hidden_dim, self.kernel_size, d, groups) for d in self.dilations]
        )
        self.out_proj = MaskedCausalConv1d(self.hidden_dim, self.feature_dim, kernel_size=1, dilation=1)

        # Statistics fitted strictly from normal-swimming trajectories.
        self.register_buffer("feat_mean", torch.zeros(self.feature_dim))
        self.register_buffer("feat_std", torch.ones(self.feature_dim))
        self.register_buffer("latent_mean", torch.zeros(self.latent_dim))
        self.register_buffer("latent_prec", torch.eye(self.latent_dim))
        self.register_buffer("recon_mean", torch.tensor(0.0))
        self.register_buffer("recon_std", torch.tensor(1.0))
        self.register_buffer("latent_dist_mean", torch.tensor(0.0))
        self.register_buffer("latent_dist_std", torch.tensor(1.0))
        self.register_buffer("score_center", torch.tensor(1.0))
        self.register_buffer("score_scale", torch.tensor(1.0))

    def _standardize(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rel, m = relative_kin_features(x, mask)
        normed = ((rel - self.feat_mean) / self.feat_std.clamp_min(1e-4)).clamp(-6.0, 6.0)
        normed = normed * m.unsqueeze(-1).to(normed.dtype)
        return normed, m

    def fit_feature_norm(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Fit per-channel mean/std strictly from valid normal-swimming frames."""
        with torch.no_grad():
            rel, m = relative_kin_features(x, mask)
            valid = rel[m]
            if valid.numel() == 0:
                return
            mean = valid.mean(dim=0).to(dtype=self.feat_mean.dtype, device=self.feat_mean.device)
            std = valid.std(dim=0, unbiased=False).clamp_min(1e-4).to(
                dtype=self.feat_std.dtype, device=self.feat_std.device
            )
            self.feat_mean.copy_(mean)
            self.feat_std.copy_(std)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(recon_normed [B,T,D], latent_seq [B,T,L], normed_input [B,T,D])``."""
        normed, m = self._standardize(x, mask)
        m_f = m.unsqueeze(-1).to(normed.dtype)

        h, m = self.in_proj(normed.transpose(1, 2), m)
        for blk in self.enc_blocks:
            h, m = blk(h, m)
        z, m = self.to_latent(h, m)
        z = z * m.unsqueeze(1).to(z.dtype)

        d, m = self.from_latent(z, m)
        for blk in self.dec_blocks:
            d, m = blk(d, m)
        recon, m = self.out_proj(d, m)

        recon_seq = recon.transpose(1, 2) * m_f
        latent_seq = z.transpose(1, 2) * m_f
        return recon_seq, latent_seq, normed

    def reconstruction_loss(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Masked smooth-L1 reconstruction loss over valid normal-swimming frames."""
        recon, _, target = self.forward(x, mask)
        m = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if mask is None else mask.to(torch.bool)
        if not m.any():
            return recon.sum() * 0.0
        elem = F.smooth_l1_loss(recon, target, reduction="none", beta=0.5)
        m_f = m.unsqueeze(-1).to(elem.dtype)
        return (elem * m_f).sum() / (m_f.sum() * elem.shape[-1]).clamp_min(1.0)

    def _window_stats(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recon, latent, target = self.forward(x, mask)
        m = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if mask is None else mask.to(torch.bool)
        m_f = m.unsqueeze(-1).to(recon.dtype)
        denom = m.sum(dim=1).clamp_min(1).to(recon.dtype)

        # Mean per-frame squared reconstruction error over valid timesteps.
        per_step_err = ((recon - target) ** 2).mean(dim=-1)
        recon_err = (per_step_err * m.to(recon.dtype)).sum(dim=1) / denom

        # Masked pooled latent embedding.
        pooled = (latent * m_f).sum(dim=1) / denom.unsqueeze(-1)
        diff = pooled - self.latent_mean
        mahal_sq = ((diff @ self.latent_prec) * diff).sum(dim=-1).clamp_min(0.0)
        latent_dist = torch.sqrt(mahal_sq + 1e-8)
        return recon_err, latent_dist, pooled

    @torch.no_grad()
    def fit_calibration(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        ridge: float = 1e-2,
        center_quantile: float = 0.90,
        relative_ridge: bool = False,
    ) -> dict[str, float]:
        """Calibrate Mahalanobis latent distance and anomaly sigmoid strictly on normal data."""
        was_training = self.training
        self.eval()
        try:
            m = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if mask is None else mask.to(torch.bool)
            _, _, pooled = self._window_stats(x, m)
            valid_win = m.any(dim=1)
            p_valid = pooled[valid_win]
            if p_valid.shape[0] == 0:
                raise ValueError("fit_calibration requires at least one valid masked window")

            mean = p_valid.mean(dim=0)
            centered = p_valid - mean
            n = max(int(p_valid.shape[0]) - 1, 1)
            cov = (centered.T @ centered) / float(n)
            eye = torch.eye(self.latent_dim, device=cov.device, dtype=cov.dtype)
            if relative_ridge:
                # Ledoit-Wolf-style trace-scaled shrinkage: scale-invariant conditioning.
                lam = float(max(1e-4, min(0.95, ridge)))
                avg_var = max(float(torch.trace(cov).item()) / float(self.latent_dim), 1e-6)
                cov_reg = (1.0 - lam) * cov + (lam * avg_var) * eye
            else:
                cov_reg = cov + ridge * eye
            prec = torch.linalg.inv(cov_reg)

            self.latent_mean.copy_(mean.to(self.latent_mean.dtype))
            self.latent_prec.copy_(prec.to(self.latent_prec.dtype))

            recon_err, latent_dist, _ = self._window_stats(x, m)
            r_v = recon_err[valid_win] if valid_win.any() else recon_err
            l_v = latent_dist[valid_win] if valid_win.any() else latent_dist

            r_mean = r_v.mean()
            r_std = r_v.std(unbiased=False).clamp_min(1e-4)
            l_mean = l_v.mean()
            l_std = l_v.std(unbiased=False).clamp_min(1e-4)
            self.recon_mean.copy_(r_mean.to(self.recon_mean.dtype))
            self.recon_std.copy_(r_std.to(self.recon_std.dtype))
            self.latent_dist_mean.copy_(l_mean.to(self.latent_dist_mean.dtype))
            self.latent_dist_std.copy_(l_std.to(self.latent_dist_std.dtype))

            z_r = (r_v - r_mean) / r_std
            z_l = (l_v - l_mean) / l_std
            raw = 0.5 * z_r + 0.5 * z_l

            q_center = torch.quantile(raw, float(center_quantile))
            q75 = torch.quantile(raw, 0.75)
            q25 = torch.quantile(raw, 0.25)
            iqr_scale = (q75 - q25) / 1.349
            raw_std = raw.std(unbiased=False)
            scale = torch.clamp(torch.maximum(iqr_scale, raw_std), min=0.5)

            self.score_center.copy_(q_center.to(self.score_center.dtype))
            self.score_scale.copy_(scale.to(self.score_scale.dtype))

            return {
                "num_windows": float(p_valid.shape[0]),
                "cov_cond": float(torch.linalg.cond(cov_reg).item()),
                "relative_ridge": bool(relative_ridge),
                "recon_mean": float(r_mean.item()),
                "recon_std": float(r_std.item()),
                "latent_dist_mean": float(l_mean.item()),
                "latent_dist_std": float(l_std.item()),
                "score_center": float(q_center.item()),
                "score_scale": float(scale.item()),
            }
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def score(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Compute normalized anomaly score in ``[0, 1]`` and passive low-motion flags."""
        was_training = self.training
        self.eval()
        try:
            m = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if mask is None else mask.to(torch.bool)
            recon_err, latent_dist, _ = self._window_stats(x, m)
            z_r = (recon_err - self.recon_mean) / self.recon_std.clamp_min(1e-4)
            z_l = (latent_dist - self.latent_dist_mean) / self.latent_dist_std.clamp_min(1e-4)
            raw = 0.5 * z_r + 0.5 * z_l
            logits = ((raw - self.score_center) / self.score_scale.clamp_min(0.5)).clamp(-20.0, 20.0)
            anomaly = torch.sigmoid(logits)
            low_motion, stillness = low_motion_indicator(x, m)
            return {
                "anomaly": anomaly,
                "raw_score": raw,
                "recon_error": recon_err,
                "latent_distance": latent_dist,
                "low_motion": low_motion,
                "stillness": stillness,
            }
        finally:
            if was_training:
                self.train()

    def fit_normal_manifold(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 2e-3,
        seed: int = 42,
        device: str | torch.device = "cpu",
        ridge: float = 1e-2,
        center_quantile: float = 0.90,
        relative_ridge: bool = False,
        groups: list[str] | None = None,
        cal_holdout_frac: float = 0.0,
    ) -> dict[str, Any]:
        """Self-contained training and calibration helper on normal-swimming windows only.

        When ``cal_holdout_frac > 0`` a group-disjoint holdout (or window split if
        fewer than 5 groups / no groups given) is reserved exclusively for
        calibration, so AE overfitting cannot deflate the anomaly quantiles.
        """
        torch.manual_seed(seed)
        dev = torch.device(device)
        self.to(dev)
        x_dev = x.to(dev, dtype=torch.float32)
        m_dev = (
            torch.ones(x_dev.shape[:2], dtype=torch.bool, device=dev)
            if mask is None
            else mask.to(dev, dtype=torch.bool)
        )
        if cal_holdout_frac > 0.0:
            if not (0.0 < cal_holdout_frac < 0.5):
                raise ValueError("cal_holdout_frac must be in (0, 0.5)")
            n = int(x_dev.shape[0])
            split_gen = torch.Generator(device="cpu").manual_seed(seed + 777)
            cal_mask = torch.zeros(n, dtype=torch.bool)
            n_cal_groups = 0
            uniq_groups = sorted({str(g) for g in groups}) if groups is not None else []
            if groups is not None and len(groups) != n:
                raise ValueError("groups must align with x")
            if len(uniq_groups) >= 5:
                perm_g = torch.randperm(len(uniq_groups), generator=split_gen)
                n_cal_g = max(1, min(len(uniq_groups) - 2, int(round(len(uniq_groups) * cal_holdout_frac))))
                cal_gset = {uniq_groups[int(i)] for i in perm_g[:n_cal_g]}
                cal_mask = torch.tensor([str(g) in cal_gset for g in groups], dtype=torch.bool)
                n_cal_groups = len(cal_gset)
            else:
                perm_w = torch.randperm(n, generator=split_gen)
                n_cal = max(1, min(n - 2, int(round(n * cal_holdout_frac))))
                cal_mask[perm_w[:n_cal]] = True
            tr_idx = torch.where(~cal_mask)[0].to(dev)
            cal_idx = torch.where(cal_mask)[0].to(dev)
            x_tr, m_tr = x_dev[tr_idx], m_dev[tr_idx]
            x_cal, m_cal = x_dev[cal_idx], m_dev[cal_idx]
            self.fit_feature_norm(x_tr, m_tr)
        else:
            x_tr, m_tr = x_dev, m_dev
            x_cal, m_cal = x_dev, m_dev
            n_cal_groups = 0
            self.fit_feature_norm(x_dev, m_dev)

        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        n = int(x_tr.shape[0])
        gen = torch.Generator(device="cpu").manual_seed(seed)
        loss_history: list[float] = []

        self.train()
        for _ in range(int(epochs)):
            perm = torch.randperm(n, generator=gen).to(dev)
            total_loss = 0.0
            steps = 0
            for start in range(0, n, int(batch_size)):
                idx = perm[start : start + int(batch_size)]
                opt.zero_grad(set_to_none=True)
                loss = self.reconstruction_loss(x_tr[idx], m_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                opt.step()
                total_loss += float(loss.item())
                steps += 1
            loss_history.append(total_loss / max(steps, 1))

        cal = self.fit_calibration(x_cal, m_cal, ridge=ridge, center_quantile=center_quantile, relative_ridge=relative_ridge)
        return {
            "epochs": int(epochs),
            "initial_loss": loss_history[0] if loss_history else 0.0,
            "final_loss": loss_history[-1] if loss_history else 0.0,
            "calibration": cal,
            "train_windows": int(x_tr.shape[0]),
            "cal_windows": int(x_cal.shape[0]),
            "cal_holdout_groups": int(n_cal_groups),
            "relative_ridge": bool(relative_ridge),
        }


def save_normality_checkpoint(
    model: NormalSwimAnomalyModel,
    path: str | Path,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save normality anomaly model checkpoint safely for ``weights_only=True`` loading."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "architecture": "normal_swim_anomaly_v1",
        "feature_dim": model.feature_dim,
        "hidden_dim": model.hidden_dim,
        "latent_dim": model.latent_dim,
        "kernel_size": model.kernel_size,
        "dilations": list(model.dilations),
        "groups_target": int(getattr(model, "groups_target", 8)),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if meta:
        payload["meta"] = meta
    torch.save(payload, dst)
    return dst


def load_normality_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[NormalSwimAnomalyModel, dict[str, Any]]:
    """Load a saved ``normal_swim_anomaly_v1`` checkpoint with ``weights_only=True``."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("architecture") != "normal_swim_anomaly_v1":
        raise ValueError("checkpoint is not a valid normal_swim_anomaly_v1 file")
    model = NormalSwimAnomalyModel(
        feature_dim=int(ckpt["feature_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        latent_dim=int(ckpt["latent_dim"]),
        kernel_size=int(ckpt["kernel_size"]),
        dilations=tuple(int(d) for d in ckpt["dilations"]),
        groups_target=int(ckpt.get("groups_target", 8)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
