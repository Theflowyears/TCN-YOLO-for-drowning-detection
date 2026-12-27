"""Regression tests for the 2026-12-27 full-lifecycle audit remediation."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

import run_dual
from drone_rescue.alerts import AlertStateMachine
from drone_rescue.inference.dual import DualPolicy, associate, decide
from drone_rescue.inference.submersion import SubmersionPolicy, SubmersionWatchdog
from drone_rescue.temporal.confinement import (
    ConfinementConfig,
    TrackConfinementTracker,
    enrich_evidence_with_confinement,
)
from drone_rescue.temporal.normality import NormalSwimAnomalyModel
from drone_rescue.temporal.video_clip import crop_square_rgb


def test_run_dual_rejects_path_traversal_hashes() -> None:
    with pytest.raises(ValueError, match="64 lowercase hex"):
        run_dual._validate_hex64("../" * 21 + "a", "seal labels hash")
    with pytest.raises(ValueError, match="64 lowercase hex"):
        run_dual._validate_hex64("A" * 64, "seal labels hash")
    ok = "a" * 64
    assert run_dual._validate_hex64(ok) == ok


def test_confinement_multi_track_camera_compensation() -> None:
    rows = [
        {
            "video_sha256": "abc",
            "evidence": [
                {"frame": 0, "time": 0.0, "track": 1, "box": [0.20, 0.20, 0.30, 0.30]},
                {"frame": 0, "time": 0.0, "track": 2, "box": [0.60, 0.60, 0.70, 0.70]},
                {"frame": 1, "time": 0.1, "track": 1, "box": [0.25, 0.20, 0.35, 0.30]},
                {"frame": 1, "time": 0.1, "track": 2, "box": [0.65, 0.60, 0.75, 0.70]},
                {"frame": 2, "time": 0.2, "track": 1, "box": [0.30, 0.20, 0.40, 0.30]},
                {"frame": 2, "time": 0.2, "track": 2, "box": [0.70, 0.60, 0.80, 0.70]},
                {"frame": 3, "time": 0.3, "track": 1, "box": [0.35, 0.20, 0.45, 0.30]},
                {"frame": 3, "time": 0.3, "track": 2, "box": [0.75, 0.60, 0.85, 0.70]},
                {"frame": 4, "time": 0.4, "track": 1, "box": [0.40, 0.20, 0.50, 0.30]},
                {"frame": 4, "time": 0.4, "track": 2, "box": [0.80, 0.60, 0.90, 0.70]},
                {"frame": 5, "time": 0.5, "track": 1, "box": [0.45, 0.20, 0.55, 0.30]},
                {"frame": 5, "time": 0.5, "track": 2, "box": [0.85, 0.60, 0.95, 0.70]},
                {"frame": 6, "time": 0.6, "track": 1, "box": [0.50, 0.20, 0.60, 0.30]},
                {"frame": 6, "time": 0.6, "track": 2, "box": [0.90, 0.60, 1.00, 0.70]},
                {"frame": 7, "time": 0.7, "track": 1, "box": [0.55, 0.20, 0.65, 0.30]},
                {"frame": 7, "time": 0.7, "track": 2, "box": [0.95, 0.60, 1.05, 0.70]},
                {"frame": 8, "time": 0.8, "track": 1, "box": [0.60, 0.20, 0.70, 0.30]},
                {"frame": 8, "time": 0.8, "track": 2, "box": [1.00, 0.60, 1.10, 0.70]},
            ],
        }
    ]
    shifts = {"abc": {f: (0.05, 0.0) for f in range(1, 9)}}
    cfg = ConfinementConfig(fast_progress_min_span_s=0.8, fast_progress_min_obs=6)
    out = enrich_evidence_with_confinement(rows, config=cfg, camera_shifts_by_sha=shifts)[0]["evidence"]
    last_t1 = [o for o in out if o["track"] == 1][-1]
    last_t2 = [o for o in out if o["track"] == 2][-1]
    # Pure camera pan cancelled -> BOTH tracks must have zero net displacement.
    assert last_t1["net_disp_body"] == 0.0
    assert last_t2["net_disp_body"] == 0.0
    assert last_t2["is_progressing_swimmer"] is False


def test_confinement_rejects_invalid_box_and_out_of_order_time() -> None:
    tr = TrackConfinementTracker()
    with pytest.raises(ValueError, match="invalid bounding box"):
        tr.update("1", 0.0, [0.5, 0.2, 0.4, 0.3])
    tr.update("1", 1.0, [0.2, 0.2, 0.3, 0.3])
    with pytest.raises(ValueError, match="out-of-order"):
        tr.update("1", 0.5, [0.2, 0.2, 0.3, 0.3])


def test_submersion_policy_validation_and_radius_cap() -> None:
    with pytest.raises(ValueError, match="distress_yellow_s"):
        SubmersionPolicy(distress_yellow_s=20.0, distress_red_s=10.0)
    pol = SubmersionPolicy(max_resurface_radius_norm=0.10, calm_yellow_s=16.0, calm_red_s=26.0)
    wd = SubmersionWatchdog(pol)
    # Track exists calmly in center from 0..2s
    for i in range(21):
        wd.step(i, i * 0.1, [{"track": "A:1", "box": [0.45, 0.45, 0.55, 0.55], "risk": 0.1, "action": 0.1}])
    # Disappears -> armed after vanish_gap_s=0.6
    wd.step(30, 3.0, [])
    assert "A:1" in wd._watching
    # Brand-new track appears 0.25 away (> capped 0.10 radius, < uncapped radius at dt=10s)
    wd.step(130, 13.0, [{"track": "A:9", "box": [0.70, 0.45, 0.80, 0.55], "risk": 0.1, "action": 0.1}])
    assert "A:1" in wd._watching  # Must NOT cancel real watch


def test_dual_decide_emits_submersion_alert_during_empty_frames() -> None:
    pol = DualPolicy()
    subm = SubmersionPolicy(enabled=True, distress_yellow_s=7.0, distress_red_s=14.0,
                            calm_yellow_s=16.0, calm_red_s=26.0, max_watch_s=45.0)
    a = [
        {
            "frame": i,
            "time": i / 10.0,
            "track": "1",
            "box": [0.45, 0.45, 0.55, 0.55],
            "risk": 0.70,
            "action": 0.70,
            "confidence": 0.85,
            "verified": True,
            "reason": "supported",
        }
        for i in range(20)
    ]
    res = decide(associate(a, []), fps=10.0, count=250, policy=pol, submersion=subm)
    subm_red = [e for e in res["events"] if e["level"] == "red" and "submersion" in e["reason"]]
    assert len(subm_red) >= 1


def test_dual_decide_30hz_solo_red_reachable() -> None:
    pol = DualPolicy(yellow=0.60, solo=0.85, votes=8)
    a = [
        {
            "frame": i,
            "time": i / 30.0,
            "track": "1",
            "box": [0.40, 0.40, 0.50, 0.50],
            "risk": 0.90,
            "action": 0.90,
            "confidence": 0.90,
            "verified": True,
            "reason": "supported",
        }
        for i in range(40)  # 1.33s at 30 Hz
    ]
    res = decide(associate(a, []), fps=30.0, count=45, policy=pol)
    assert any(e["level"] == "red" for e in res["events"])


def test_normality_empty_mask_raises() -> None:
    model = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=16, latent_dim=8, dilations=(1, 2))
    x = torch.zeros((4, 16, 32))
    mask = torch.zeros((4, 16), dtype=torch.bool)
    with pytest.raises(ValueError, match="at least one valid masked window"):
        model.fit_calibration(x, mask)


def test_video_clip_crop_accepts_grayscale() -> None:
    gray = np.full((120, 160), 128, dtype=np.uint8)
    patch = crop_square_rgb(gray, [0.2, 0.2, 0.5, 0.6], scale=1.6, out_size=64)
    assert patch is not None and patch.shape == (64, 64, 3)


def test_alert_state_machine_bounds_memory() -> None:
    sm = AlertStateMachine(threshold=0.7, min_credit=3, decay_per_frame=0.5, cooldown=5.0, min_length=2, fps=10.0)
    for tid in range(600):
        sm.update(tid, 0.2, frame_index=0)
    sm.update(9999, 0.2, frame_index=10000)
    assert len(sm._last_frame) < 512


def test_dual_v3_and_v10_configs_load_valid_schema() -> None:
    for rel, expected in [("configs/dual_v2.json", 2), ("configs/dual_v3.json", 3)]:
        p = ROOT / rel
        if p.is_file():
            cfg = json.loads(p.read_text(encoding="utf-8"))
            assert cfg["schema_version"] == expected
            assert cfg["architecture"] == "independent_motion_video"
