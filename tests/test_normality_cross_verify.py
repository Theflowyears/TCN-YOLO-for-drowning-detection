"""CPU unit tests for NormalSwimAnomalyModel and Dual cross-verification policy."""
from pathlib import Path
import torch

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, cross_verify_motion, decide
from drone_rescue.temporal.normality import (
    NormalSwimAnomalyModel,
    load_normality_checkpoint,
    low_motion_indicator,
    save_normality_checkpoint,
)


def _synth_normal_swim(n: int = 80, t: int = 16, seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    phase = torch.linspace(0, 2 * torch.pi, t).unsqueeze(0).expand(n, t) + torch.rand(n, 1, generator=g) * 2 * torch.pi
    x = torch.zeros(n, t, 32)
    x[..., 0] = 0.04
    x[..., 1] = 0.45
    x[..., 2] = 0.42 + 0.02 * torch.sin(phase)
    x[..., 3] = 0.40
    x[..., 8] = 0.22 + 0.04 * torch.sin(phase)
    x[..., 15] = 0.06 + 0.01 * torch.cos(phase)
    x[..., 24] = 0.018 + 0.002 * torch.randn(n, t, generator=g)
    x[..., 25] = 0.002 * torch.sin(phase)
    x[..., 26] = torch.hypot(x[..., 24], x[..., 25])
    x[..., 31] = 3.0
    return x


def _synth_thrashing(n: int = 24, t: int = 16, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = _synth_normal_swim(n, t, seed=seed)
    x[..., 8] = 0.65 + 0.18 * torch.randn(n, t, generator=g).abs()
    x[..., 15] = 0.48 + 0.12 * torch.randn(n, t, generator=g).abs()
    x[..., 24] = 0.002 * torch.randn(n, t, generator=g)
    x[..., 25] = 0.025 * torch.randn(n, t, generator=g)
    x[..., 26] = torch.hypot(x[..., 24], x[..., 25])
    x[..., 29] = 0.55 + 0.15 * torch.randn(n, t, generator=g).abs()
    return x


def _make_pair(frame: int, fps: float, pa: float, pb: float | None = None, *,
               anomaly: float | None = None, low_motion: bool = False):
    a = dict(
        frame=frame, time=frame / fps, track=1, box=(0.2, 0.2, 0.3, 0.4),
        risk=pa, action=pa, confidence=0.9, verified=True, reason="supported",
        valid_steps=16, vessel=False, anomaly=anomaly, low_motion=low_motion,
    )
    if pb is None:
        return (a, None, "motion_only", 0.0)
    b = dict(
        frame=frame, time=frame / fps, track=2, box=(0.2, 0.2, 0.3, 0.4),
        risk=pb, action=pb, confidence=0.9, verified=True, reason="supported",
        valid_steps=16,
    )
    return (a, b, "stable", 0.9)


def test_normality_model_strict_causality():
    torch.manual_seed(0)
    model = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=32, latent_dim=8).eval()
    x1 = _synth_normal_swim(4, 16, seed=1)
    x2 = x1.clone()
    x2[:, 9:, :] += 5.0  # Perturb strictly future steps > 8
    m = torch.ones(4, 16, dtype=torch.bool)
    with torch.no_grad():
        r1, z1, _ = model(x1, m)
        r2, z2, _ = model(x2, m)
    assert torch.allclose(r1[:, :9, :], r2[:, :9, :], atol=1e-6)
    assert torch.allclose(z1[:, :9, :], z2[:, :9, :], atol=1e-6)


def test_normality_fit_separation_and_checkpoint_roundtrip(tmp_path: Path):
    norm_train = _synth_normal_swim(90, 16, seed=42)
    norm_val = _synth_normal_swim(30, 16, seed=99)
    thrash = _synth_thrashing(30, 16, seed=7)

    model = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=32, latent_dim=8)
    stats = model.fit_normal_manifold(norm_train, epochs=15, batch_size=32, lr=5e-3, seed=42, device="cpu")
    assert stats["final_loss"] <= stats["initial_loss"]

    s_norm = model.score(norm_val)["anomaly"]
    s_thr = model.score(thrash)["anomaly"]
    assert float(s_thr.mean()) > float(s_norm.mean()) + 0.35
    assert float(s_norm.mean()) < 0.50
    assert float(s_thr.mean()) > 0.70

    ckpt_path = tmp_path / "normality.pt"
    save_normality_checkpoint(model, ckpt_path, meta={"tag": "unit_test"})
    loaded, ckpt = load_normality_checkpoint(ckpt_path, device="cpu")
    assert ckpt["architecture"] == "normal_swim_anomaly_v1"
    s_loaded = loaded.score(thrash)["anomaly"]
    assert torch.allclose(s_thr, s_loaded, atol=1e-6)


def test_low_motion_indicator():
    x_still = torch.zeros(2, 16, 32)
    x_still[..., 8] = 0.02
    x_still[..., 15] = 0.01
    x_still[..., 26] = 0.001
    mask_ok = torch.ones(2, 16, dtype=torch.bool)
    mask_short = torch.zeros(2, 16, dtype=torch.bool)
    mask_short[:, :4] = True

    is_low, still = low_motion_indicator(x_still, mask_ok)
    assert is_low.all()
    assert (still > 0.5).all()

    is_low_short, _ = low_motion_indicator(x_still, mask_short, min_steps=6)
    assert not is_low_short.any()

    x_swim = _synth_normal_swim(2, 16)
    is_low_swim, _ = low_motion_indicator(x_swim, mask_ok)
    assert not is_low_swim.any()


def test_low_motion_wave_background_face_down():
    mask_ok = torch.ones(1, 16, dtype=torch.bool)
    # Exact ud_04 face-down profile in choppy waves: high ch8 wave flow, tiny ch15 excess & ch26 speed
    x_facedown = torch.zeros(1, 16, 32)
    x_facedown[..., 8] = 0.28
    x_facedown[..., 15] = 0.008
    x_facedown[..., 26] = 0.0017
    is_low_fd, still_fd = low_motion_indicator(x_facedown, mask_ok)
    assert bool(is_low_fd.item()) is True
    assert float(still_fd.item()) > 0.5

    # Active splashing (ud_07 profile): high ch15 excess flow -> NOT low motion
    x_splash = torch.zeros(1, 16, 32)
    x_splash[..., 8] = 0.45
    x_splash[..., 15] = 0.24
    x_splash[..., 26] = 0.0006
    is_low_sp, _ = low_motion_indicator(x_splash, mask_ok)
    assert bool(is_low_sp.item()) is False


def test_cross_verify_quadrants_and_decide_integration():
    cv = CrossVerifyPolicy()
    fps = 10.0

    # Pure function checks
    assert cross_verify_motion(0.9, 0.8, cv=cv)["quadrant"] == "confirmed_abnormal"
    assert cross_verify_motion(0.9, 0.2, low_motion=False, cv=cv)["quadrant"] == "normal_swim_suppressed"
    assert cross_verify_motion(0.9, 0.2, low_motion=True, cv=cv)["quadrant"] == "passive_guarded"
    assert cross_verify_motion(0.9, 0.45, low_motion=False, cv=cv)["quadrant"] == "borderline_needs_video"
    assert cross_verify_motion(0.3, 0.9, cv=cv)["quadrant"] == "unknown_anomaly_review"
    assert cross_verify_motion(0.3, 0.2, cv=cv)["quadrant"] == "normal_tracking"

    # Q1: confirmed abnormal -> Red solo allowed
    q1 = decide([_make_pair(f, fps, 0.90, anomaly=0.80) for f in range(15)], fps, 20, cross_verify=cv)
    assert any(e["level"] == "red" for e in q1["events"])

    # Q2: normal swimming false alarm -> suppressed, 0 Red alerts
    q2 = decide([_make_pair(f, fps, 0.90, anomaly=0.15, low_motion=False) for f in range(15)], fps, 20, cross_verify=cv)
    assert not any(e["level"] == "red" for e in q2["events"])
    assert all(o["suppressed_by_normality"] for o in q2["observations"])
    assert all(o["cv_quadrant"] == "normal_swim_suppressed" for o in q2["observations"])

    # Passive guard: silent/motionless floating -> NOT vetoed, Red allowed + review requested
    pg = decide([_make_pair(f, fps, 0.90, anomaly=0.15, low_motion=True) for f in range(15)], fps, 20, cross_verify=cv)
    assert any(e["level"] == "red" for e in pg["events"])
    assert all(o["cv_quadrant"] == "passive_guarded" and o["review_requested"] for o in pg["observations"])

    # Q3: unknown high anomaly -> Yellow anomaly_review, no solo Red
    q3 = decide([_make_pair(f, fps, 0.30, anomaly=0.90) for f in range(15)], fps, 20, cross_verify=cv)
    assert any(e["level"] == "yellow" and e["reason"] == "anomaly_review" for e in q3["events"])
    assert not any(e["level"] == "red" for e in q3["events"])
    assert all(o["review_requested"] for o in q3["observations"])

    # Borderline: blocks solo Red, allows dual-branch agreement fast Red
    bl_solo = decide([_make_pair(f, fps, 0.90, anomaly=0.45) for f in range(15)], fps, 20, cross_verify=cv)
    assert not any(e["level"] == "red" for e in bl_solo["events"])
    bl_dual = decide([_make_pair(f, fps, 0.90, pb=0.90, anomaly=0.45) for f in range(10)], fps, 20, cross_verify=cv)
    assert any(e["level"] == "red" and e["reason"] == "agreement" for e in bl_dual["events"])

    # Backward compatibility: cross_verify=None matches baseline identically
    pairs = [_make_pair(f, fps, 0.90, anomaly=0.15) for f in range(15)]
    base = decide(pairs, fps, 20, DualPolicy())
    assert any(e["level"] == "red" for e in base["events"])
    assert "cv_quadrant" not in base["observations"][0]


def test_semantic_person_fallback_rescues_unverified_track():
    fps = 10.0

    def _pair(frame: int, *, reason: str = "unverified_person", valid_steps: int = 16, status: str = "stable"):
        a = dict(
            frame=frame, time=frame / fps, track=1, box=(0.2, 0.2, 0.3, 0.4),
            risk=0.0, action=0.92, confidence=0.9, verified=False, reason=reason,
            valid_steps=valid_steps, vessel=False, anomaly=0.80, low_motion=False,
        )
        b = dict(
            frame=frame, time=frame / fps, track=2, box=(0.2, 0.2, 0.3, 0.4),
            risk=0.90, action=0.90, confidence=0.9, verified=True, reason="supported",
            valid_steps=16,
        )
        return (a, b, status, 0.9 if status == "stable" else 0.0)

    cv_off = CrossVerifyPolicy(semantic_person_fallback=False)
    cv_on = CrossVerifyPolicy(semantic_person_fallback=True)

    # Disabled: 0 Red alerts
    r_off = decide([_pair(f) for f in range(10)], fps, 20, cross_verify=cv_off)
    assert not any(e["level"] == "red" for e in r_off["events"])
    assert all(not o["fallback_verified"] for o in r_off["observations"])

    # Enabled: rescued with 0.95 * action = 0.874 -> dual agreement (and solo-red reachable)
    r_on = decide([_pair(f) for f in range(10)], fps, 20, cross_verify=cv_on)
    assert any(e["level"] == "red" and e["reason"] == "agreement" for e in r_on["events"])
    assert all(o["fallback_verified"] and abs(o["raw_motion_risk"] - 0.92 * 0.95) < 1e-6 for o in r_on["observations"])

    # Guards: weak_only, valid_steps < 8, or non-stable status must NOT trigger fallback
    for kwargs in ({"reason": "weak_only"}, {"valid_steps": 5}, {"status": "pending"}):
        r_blk = decide([_pair(f, **kwargs) for f in range(10)], fps, 20, cross_verify=cv_on)
        assert not any(o["fallback_verified"] for o in r_blk["observations"])
        assert not any(e["level"] == "red" for e in r_blk["events"])


def test_decouple_fast_review_rescues_agreement_and_keeps_guards():
    fps = 10.0

    def _pair(
        frame: int,
        *,
        action: float = 0.90,
        pb: float | None = 0.88,
        reason: str = "unverified_person",
        valid_steps: int = 12,
        ambiguous: bool = False,
        status: str = "stable",
        vessel: bool = False,
        anomaly: float = 0.80,
        low_motion: bool = False,
    ):
        a = dict(
            frame=frame, time=frame / fps, track=1, box=(0.2, 0.2, 0.3, 0.4),
            risk=0.0, action=action, confidence=0.9, verified=False, reason=reason,
            valid_steps=valid_steps, ambiguous=ambiguous, vessel=vessel,
            anomaly=anomaly, low_motion=low_motion,
        )
        if pb is None:
            return (a, None, "motion_only", 0.0)
        b = dict(
            frame=frame, time=frame / fps, track=2, box=(0.2, 0.2, 0.3, 0.4),
            risk=pb, action=pb, confidence=0.9, verified=True, reason="supported",
            valid_steps=16,
        )
        return (a, b, status, 0.9 if status == "stable" else 0.0)

    cv_no_fb = CrossVerifyPolicy(semantic_person_fallback=False)

    # 1. Default decouple_fast_review=False -> 0 Red and field omitted
    r_def = decide([_pair(f) for f in range(10)], fps, 20, DualPolicy())
    assert not any(e["level"] == "red" for e in r_def["events"])
    assert "fast_review_decoupled" not in r_def["observations"][0]

    # 2. Enabled with cross_verify=None -> agreement Red while verified stays False
    r_raw = decide([_pair(f) for f in range(10)], fps, 20, DualPolicy(), decouple_fast_review=True, explain=True)
    red_raw = [e for e in r_raw["events"] if e["level"] == "red"]
    assert red_raw and red_raw[0]["reason"] == "agreement"
    assert all(not o["verified"] and o["fast_review_decoupled"] for o in r_raw["observations"])

    # 3. Enabled with CrossVerifyPolicy(semantic_person_fallback=False) -> agreement Red
    r_cv = decide([_pair(f) for f in range(10)], fps, 20, DualPolicy(), cross_verify=cv_no_fb, decouple_fast_review=True)
    red_cv = [e for e in r_cv["events"] if e["level"] == "red"]
    assert red_cv and red_cv[0]["reason"] == "agreement"
    assert all(not o["verified"] and o["fast_review_decoupled"] and not o["fallback_verified"] for o in r_cv["observations"])

    # 4. Solo TCN Red MUST stay strictly blocked when B missing or pb < 0.80
    for pb_val in (None, 0.78):
        r_solo = decide([_pair(f, pb=pb_val) for f in range(16)], fps, 25, DualPolicy(), decouple_fast_review=True)
        assert not any(e["level"] == "red" for e in r_solo["events"])
        assert all(not o["fast_review_decoupled"] for o in r_solo["observations"])

    # 5. Safety guards must block decoupled fast Red
    for kwargs in (
        {"reason": "weak_only"},
        {"valid_steps": 5},
        {"ambiguous": True},
        {"status": "pending"},
        {"vessel": True},
    ):
        r_blk = decide([_pair(f, **kwargs) for f in range(12)], fps, 20, DualPolicy(), vessel_context=True, decouple_fast_review=True)
        assert not any(e["level"] == "red" for e in r_blk["events"]), f"guard failed for {kwargs}"

    # 6. Cross-verify normality veto blocks decoupled fast Red
    r_veto = decide(
        [_pair(f, anomaly=0.15, low_motion=False) for f in range(12)],
        fps, 20, DualPolicy(), cross_verify=cv_no_fb, decouple_fast_review=True,
    )
    assert not any(e["level"] == "red" for e in r_veto["events"])
    assert all(o["fast_review_decoupled"] for o in r_veto["observations"])
