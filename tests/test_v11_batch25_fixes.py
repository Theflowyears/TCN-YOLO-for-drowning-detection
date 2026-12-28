"""Batch 2.5 unit tests: #2 semantic L2 checkpoint round-trip + #17 disjoint filter."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW
from scripts.v8_multi_water_retrain import fit_semantic_l2norm_weighted
from scripts.v11_batch25_oof_opt import select_pseudo_negatives


def test_semantic_l2norm_checkpoint_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(60, VIDEO_CLIP_DIM)).astype(np.float32)
    x *= rng.uniform(0.3, 3.0, size=(60, 1)).astype(np.float32)  # varied norms
    y = (rng.random(60) < 0.5).astype(np.int64)
    sw = np.ones(60, dtype=np.float32)
    clf = fit_semantic_l2norm_weighted(x, y, sw)
    tn = float(clf.target_norm.item())
    assert tn > 0.0
    ck = {
        "state_dict": {k: v.detach().cpu() for k, v in clf.state_dict().items()},
        "feature_profile": VIDEO_CLIP_PROFILE, "feature_dim": VIDEO_CLIP_DIM,
        "window": VIDEO_CLIP_WINDOW, "min_length": 3, "dilations": (1,),
        "motion_transform": VIDEO_CLIP_PROFILE, "temperature": 1.0, "branch": "surface",
        "ensemble_size": 1, "member_sha256": [], "diagnostic_only": True,
    }
    p = tmp_path / "semantic.pth"
    torch.save(ck, p)
    rl, _ = load_tcn_checkpoint(p, device="cpu")
    assert float(rl.target_norm.item()) == pytest.approx(tn, rel=1e-6)
    v = torch.from_numpy(x[:4]).unsqueeze(1)
    with torch.no_grad():
        l0, _ = clf(v)
        l1, _ = rl(v)
        assert torch.allclose(l0, l1, atol=1e-5)
        # per-sample norm invariance: scaling embedding norm must not change logits
        for scale in (0.5, 3.0):
            ls, _ = rl(v * scale)
            assert torch.allclose(l1, ls, atol=1e-4), f"norm-scale {scale} changed logits"


def test_pneg_disjoint_filter():
    manifold = {
        "pools": ["round4_public_normal", "sup_v4_A_neg", "round4_public_normal",
                  "round4_public_normal", "round4_public_normal"],
        "groups": ["g_ok", "g_sup", "g_va", "g_sha", "g_wid"],
        "shas": ["s0", "s1", "s2", "va_sha", "s4"],
        "window_ids": ["w0", "w1", "w2", "w3", "tr_w"],
    }
    keep = select_pseudo_negatives(manifold, va_groups={"g_va"}, va_shas={"va_sha"}, tr_wids={"tr_w"})
    assert keep == [0]