"""Stage 3 production bundle tests (graceful skip when bundle not yet exported)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

PROD = ROOT / "outputs/experiments/dual_v11/production_final"


def _bundle_or_skip():
    cfg_p = PROD / "v11_deployment_config.json"
    if not cfg_p.is_file():
        pytest.skip("production bundle not exported yet")
    return json.loads(cfg_p.read_text(encoding="utf-8"))


def test_production_bundle_integrity():
    cfg = _bundle_or_skip()
    import hashlib
    from drone_rescue.temporal.tcn import load_tcn_checkpoint
    from drone_rescue.temporal.normality import load_normality_checkpoint
    from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM

    assert cfg["schema_version"] == "dual_v11_production_v1"
    assert cfg["winner"] in ("C3", "C6")
    for name, sha in cfg["sha256"].items():
        p = PROD / name
        assert p.is_file(), name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, f"SHA mismatch: {name}"
    cpu = torch.device("cpu")
    xb, mb = torch.randn(2, 16, 32), torch.ones(2, 16, dtype=torch.bool)
    for key in ("surface", "aerial"):
        mod, _ = load_tcn_checkpoint(PROD / cfg["motion_weights"][key], device=cpu)
        with torch.no_grad():
            lg, _ = mod(xb, mb)
        assert torch.isfinite(lg).all()
    smod, _ = load_tcn_checkpoint(PROD / cfg["semantic_weights"], device=cpu)
    assert float(smod.target_norm.item()) > 0.0
    with torch.no_grad():
        lg, _ = smod(torch.randn(2, 1, VIDEO_CLIP_DIM))
    assert torch.isfinite(lg).all()
    nmod, _ = load_normality_checkpoint(PROD / cfg["normality_weights"], device=cpu)
    with torch.no_grad():
        sc = nmod.score(xb, mb)
    assert torch.isfinite(sc["anomaly"]).all()


def test_deployment_config_policy_instantiation():
    cfg = _bundle_or_skip()
    from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy

    cv = CrossVerifyPolicy(**cfg["cross_verify_policy"])
    assert cv.damping_mode == "logit" and cv.normal_logit_penalty == 1.0
    presets = cfg["calibration"]["op_presets"]
    assert set(presets) >= {"legacy_raw_t1", "pool_hybrid_platt_map",
                            "pool_hybrid_oof_tpr_match", "pool_hybrid_oof_fpr_075"}
    assert cfg["recommended_operating_point"] in presets
    assert cfg["operating_point_profiles"]["recall_calibrated_default"] == "pool_hybrid_platt_map"
    leg = presets["legacy_raw_t1"]
    pol = DualPolicy(yellow=leg["yellow"]["threshold"], solo=leg["solo"]["threshold"], fast=leg["fast"]["threshold"])
    assert 0.0 < pol.yellow < pol.fast <= 1.0
    hyb = presets["pool_hybrid_oof_fpr_075"]
    for role in ("pool_indoor", "non_pool"):
        op = hyb[role]
        assert op["yellow"] < min(op["solo"], op["fast"])
        for key in ("yellow", "solo", "fast", "fast_branch_min", "decouple_semantic_min", "passive_semantic_min"):
            assert 0.05 <= op[key] <= 0.98
    for regime, params in cfg["calibration"]["full_fit_platt"].items():
        assert params["tcn"][0] > 0 and params["sem"][0] > 0, regime