"""Batch 2 Stage 1 targeted tests: physics aug (#1), normality holdout (#7), logit damping (#13)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, _logit_damp, cross_verify_motion, fuse
from drone_rescue.temporal.normality import NormalSwimAnomalyModel
from scripts.v8_multi_water_retrain import apply_physics_preserving_aug, train_v8_member


def _make_windows(n=24, seed=7):
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(n, 16, 32)
    x[..., 0] = 0.04
    x[..., 1] = 0.5
    x[..., 2] = 0.55 + 0.05 * torch.rand(n, 16, generator=g)
    x[..., 3] = 0.35 + 0.05 * torch.rand(n, 16, generator=g)
    x[..., 4:8] = 0.2 + 0.1 * torch.rand(n, 16, 4, generator=g)
    x[..., 8:16] = 0.1 + 0.2 * torch.rand(n, 16, 8, generator=g)
    hist = torch.rand(n, 16, 6, generator=g)
    x[..., 16:22] = hist / hist.sum(-1, keepdim=True)
    x[..., 22] = 0.25
    x[..., 23] = 1.0
    dx = 0.004 * torch.randn(n, 16, generator=g)
    dy = 0.002 * torch.randn(n, 16, generator=g)
    x[..., 24] = dx
    x[..., 25] = dy
    x[..., 26] = torch.hypot(dx, dy)
    x[..., 27] = 0.001
    x[..., 28] = 0.01
    x[..., 29] = 0.02
    x[..., 31] = 3.0
    m = torch.ones(n, 16, dtype=torch.bool)
    return x, m


def test_physics_aug_preserves_contrast_simplex_and_straightness():
    x, m = _make_windows()
    bx, bm = x.clone(), m.clone()
    gen = torch.Generator().manual_seed(123)
    bx, bm = apply_physics_preserving_aug(bx, bm, gen)
    # untouched channels
    assert torch.equal(bx[..., 0], x[..., 0])
    assert torch.equal(bx[..., 23], x[..., 23])
    # shared brightness shift keeps contrast where not clamped
    contrast_old = x[..., 2] - x[..., 3]
    contrast_new = bx[..., 2] - bx[..., 3]
    changed = (bx[..., 2] != x[..., 2])
    assert changed.any(), "augmentation never triggered"
    assert torch.allclose(contrast_new[changed], contrast_old[changed], atol=1e-6)
    # histogram simplex on has_flow frames
    hist = bx[..., 16:22]
    assert (hist >= 0).all()
    sums = hist.sum(-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)
    # speed == hypot(dx, dy) preserved everywhere (incl. merged dropout successors)
    assert torch.allclose(bx[..., 26], torch.hypot(bx[..., 24], bx[..., 25]), atol=1e-6)
    # cumsum straightness invariant under trajectory-level scaling: compare with
    # scale-free formulation net/path (the +0.01 in the model formula breaks exact
    # invariance by design; here we verify the underlying geometry is preserved).
    no_drop = (bm == m).all(dim=1)
    assert no_drop.any()
    for r in torch.where(no_drop)[0][:5]:
        def straight(xx):
            sdx = xx[:, 24] * xx[:, 31]
            sdy = xx[:, 25] * xx[:, 31]
            net = torch.hypot(sdx.cumsum(0), sdy.cumsum(0))
            path = torch.hypot(sdx, sdy).cumsum(0)
            return net / path.clamp_min(1e-8)
        assert torch.allclose(straight(bx[r]), straight(x[r]), atol=1e-4)
    # dropout displacement conservation: total sum(dx*gap) over valid frames conserved
    dropped = (bm != m).any(dim=1)
    for r in torch.where(dropped)[0]:
        tot_old = (x[r, :, 24] * x[r, :, 31] * m[r]).sum()
        tot_new = (bx[r, :, 24] * bx[r, :, 31] * bm[r]).sum()
        # aug may rescale kinematics by s_kin if sample also in do_aug; compare ratio dx:dy instead
        sdx_old = (x[r, :, 24] * x[r, :, 31] * m[r]).sum()
        sdy_old = (x[r, :, 25] * x[r, :, 31] * m[r]).sum()
        sdy_new = (bx[r, :, 25] * bx[r, :, 31] * bm[r]).sum()
        if abs(float(sdx_old)) > 1e-8 and abs(float(sdy_old)) > 1e-8:
            assert math.isclose(float(tot_new / sdy_new), float(sdx_old / sdy_old), rel_tol=2e-3)


def test_normality_holdout_and_relative_ridge():
    torch.manual_seed(0)
    n = 60
    groups = [f"g{i % 10}" for i in range(n)]
    base = torch.randn(n, 16, 32) * 0.1
    for scale in (1e-3, 1e3):
        x = base * scale
        model = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=32, latent_dim=8, dilations=(1,))
        stats = model.fit_normal_manifold(
            x, epochs=2, batch_size=32, lr=2e-3, seed=42, device="cpu",
            ridge=0.10, center_quantile=0.95, relative_ridge=True,
            groups=groups, cal_holdout_frac=0.20,
        )
        assert stats["train_windows"] + stats["cal_windows"] == n
        assert stats["cal_holdout_groups"] >= 1
        assert torch.isfinite(model.latent_prec).all()
        cond = stats["calibration"]["cov_cond"]
        assert cond < 1e4, f"ill-conditioned at scale {scale}: {cond}"
        sc = model.score(x[:4])
        assert torch.isfinite(sc["anomaly"]).all()
    # default legacy path unchanged shape of behavior
    model2 = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=32, latent_dim=8, dilations=(1,))
    st2 = model2.fit_normal_manifold(base, epochs=2, batch_size=32, seed=42, device="cpu")
    assert st2["train_windows"] == st2["cal_windows"] == n
    assert st2["cal_holdout_groups"] == 0


def test_cross_verify_logit_damping_and_fuse_eps():
    cv_log = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, damping_mode="logit",
                               normal_logit_penalty=1.5)
    def logit(p):
        return math.log(p / (1 - p))
    for pa in (0.65, 0.80, 0.92):
        res = cross_verify_motion(pa, 0.10, yellow=0.60, cv=cv_log)
        assert res["quadrant"] == "normal_swim_suppressed"
        shift = logit(res["effective_risk"]) - logit(pa)
        assert abs(shift + 1.5) < 1e-6
    # borderline continuity at alpha=1 (anomaly == confirm boundary handled by confirmed branch)
    res_b = cross_verify_motion(0.80, 0.4499999, yellow=0.60, cv=cv_log)
    assert abs(res_b["effective_risk"] - 0.80) < 1e-4
    # default multiplicative mode identical to legacy
    cv_def = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25)
    r_def = cross_verify_motion(0.9, 0.10, yellow=0.60, cv=cv_def)
    assert abs(r_def["effective_risk"] - 0.9 * 0.55) < 1e-12
    # fuse eps ablation
    assert fuse(1e-5, 0.9, 0.7, eps=1e-6) < fuse(1e-5, 0.9, 0.7)
    assert fuse(0.8, 0.7, 0.7) == fuse(0.8, 0.7, 0.7, eps=1e-3)
    # _logit_damp monotone
    assert _logit_damp(0.9, 1.5) > _logit_damp(0.7, 1.5)


def test_train_v8_member_physics_aug_smoke():
    x, m = _make_windows(n=12, seed=3)
    y = torch.tensor([0, 1] * 6)
    f = torch.zeros(12, 16, dtype=torch.long)
    sw = torch.ones(12)
    model = train_v8_member(
        x, m, y, f, sw, hidden_dim=16, layers=2, dilations=(1, 2),
        ssl_ckpt=None, seed=11, device=torch.device("cpu"), epochs=2, batch_size=8,
        physics_aug=True,
    )
    with torch.no_grad():
        wl, fl = model(x, m)
    assert torch.isfinite(wl).all() and torch.isfinite(fl).all()