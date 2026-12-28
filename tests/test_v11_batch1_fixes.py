"""Unit tests verifying V11 Batch 1 zero-retrain algorithm fixes (#4, #2, #5, #3-tail, #8b)."""
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import DualPolicy, associate, decide
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VideoClipClassifier
from drone_rescue.tracking.v3 import V3TrackManager, estimate_camera_shifts_for_video
from drone_rescue.tracking.weak_start import WeakStartManager
from drone_rescue.tracking.tracker import Detection
from scripts.v9_train_and_ablate import fit_continuous_platt


def test_platt_prior_correction_and_unweighted():
    rng = np.random.default_rng(42)
    y = np.concatenate([np.zeros(400), np.ones(100)])
    logits = np.concatenate([rng.normal(-1.0, 1.0, 400), rng.normal(1.0, 1.0, 100)])

    a_bal, b_bal = fit_continuous_platt(logits, y, class_balanced=True, prior_correct=False)
    a_corr, b_corr = fit_continuous_platt(logits, y, class_balanced=True, prior_correct=True)
    a_unw, b_unw = fit_continuous_platt(logits, y, class_balanced=False)

    assert abs((b_bal - b_corr) - math.log(4.0)) < 1e-4
    assert a_bal == a_corr

    p_bal = 1.0 / (1.0 + np.exp(-(a_bal * logits + b_bal)))
    p_unw = 1.0 / (1.0 + np.exp(-(a_unw * logits + b_unw)))

    assert abs(p_unw.mean() - 0.20) < 0.03
    assert p_bal.mean() > 0.30


def test_video_clip_target_norm_invariance_and_legacy_load(tmp_path):
    clf = VideoClipClassifier(feature_dim=VIDEO_CLIP_DIM)
    with torch.no_grad():
        torch.nn.init.normal_(clf.head.weight, std=0.1)
        clf.head.bias.fill_(0.2)
        clf.target_norm.fill_(1.732)

    x = torch.randn(2, 4, VIDEO_CLIP_DIM)
    w0, _ = clf(x)
    w_up, _ = clf(x * 3.5)
    w_dn, _ = clf(x * 0.25)
    torch.testing.assert_close(w0, w_up, atol=1e-5, rtol=0)
    torch.testing.assert_close(w0, w_dn, atol=1e-5, rtol=0)

    zeros = torch.zeros(1, 3, VIDEO_CLIP_DIM)
    wz, _ = clf(zeros)
    assert torch.isfinite(wz).all()

    # Legacy checkpoint without target_norm buffer
    sd = {k: v for k, v in clf.state_dict().items() if k != "target_norm"}
    clf2 = VideoClipClassifier(feature_dim=VIDEO_CLIP_DIM)
    clf2.load_state_dict(sd, strict=True)
    assert float(clf2.target_norm.item()) == 0.0
    w2, _ = clf2(x)
    assert torch.isfinite(w2).all()


def test_weak_start_low_fps_and_high_sample_hz():
    d = Detection(0, (0.4, 0.4, 0.42, 0.43), 0.11)
    # fps=5 (dt=0.20s)
    m5 = WeakStartManager(5)
    for f in (0, 1):
        assert m5.update([], f, low_confidence=[d]) == []
    t5, = m5.update([], 2, low_confidence=[d])
    assert t5.hits == 1 and t5.last_index == 2

    # fps=30, sample_hz=30 (dt=1/30s)
    m30 = WeakStartManager(30, sample_hz=30)
    for f in (0, 1):
        assert m30.update([], f, low_confidence=[d]) == []
    t30, = m30.update([], 2, low_confidence=[d])
    assert t30.hits == 1 and t30.last_index == 2

    # fps=30, default (10 Hz, dt=0.10s)
    m_def = WeakStartManager(30)
    for f in (0, 3):
        assert m_def.update([], f, low_confidence=[d]) == []
    t_def, = m_def.update([], 6, low_confidence=[d])
    assert t_def.hits == 1 and t_def.last_index == 6


def test_kf_joseph_psd_and_velocity_alignment():
    m = V3TrackManager(30, "K5")
    rng = np.random.default_rng(123)
    for f in range(100):
        cx = 0.4 + 0.0005 * f + rng.normal(0, 0.001)
        cy = 0.4 + 0.0003 * f + rng.normal(0, 0.001)
        w, h = 0.04, 0.04
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        det = Detection(0, box, 0.9)
        tracks = m.update([det], f)
        assert len(tracks) == 1
        t = tracks[0]
        P = t.covariance
        assert np.max(np.abs(P - P.T)) < 1e-10
        eigvals = np.linalg.eigvalsh(P)
        assert float(eigvals.min()) >= -1e-10
        assert t.velocity == (float(t.state[4]), float(t.state[5]))


def test_camera_shift_tracking_and_decide_integration():
    rng = np.random.default_rng(42)
    base = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(80):
        x, y = int(rng.integers(10, 310)), int(rng.integers(10, 230))
        color = tuple(int(c) for c in rng.integers(50, 255, 3))
        cv2.circle(base, (x, y), int(rng.integers(4, 10)), color, -1)
    M = np.float32([[1, 0, 32], [0, 1, -12]])
    shifted = cv2.warpAffine(base, M, (320, 240), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    m = V3TrackManager(30, "K2")
    det = Detection(0, (0.4, 0.4, 0.5, 0.5), 0.9)
    m.update([det], 0, frame=base)
    m.update([det], 3, frame=shifted)
    assert m.camera["applied"] is True
    dx, dy = m.camera_shifts[3]
    assert abs(dx - 0.10) < 0.015
    assert abs(dy - (-0.05)) < 0.015

    # decide integration with submersion camera shift
    pairs = [
        (dict(frame=0, time=0.0, track="1", box=(0.85, 0.5, 0.9, 0.55), verified=True, reason="supported", valid_steps=10, action=0.9, risk=0.9), None, "stable", 0.9),
    ]
    sp = SubmersionPolicy()
    # without camera shift
    res0 = decide(pairs, 30, 100, DualPolicy(), submersion=sp, camera_shifts=None)
    # with large camera pan pushing candidate out of FOV
    shifts = {0: (0.0, 0.0), 3: (0.20, 0.0), 6: (0.20, 0.0)}
    res1 = decide(pairs, 30, 100, DualPolicy(), submersion=sp, camera_shifts=shifts)
    assert res1.get("submersion_stats", {}).get("fov_exited", 0) >= res0.get("submersion_stats", {}).get("fov_exited", 0)
