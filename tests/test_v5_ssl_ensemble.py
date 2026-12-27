"""Verification tests for V5 SSL-pretrained 3-seed MotionEnsemble experiment."""
from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.temporal.tcn import MotionEnsemble, load_tcn_checkpoint
from scripts.historical_holdouts import identity, protection
from scripts.train_video_clip_head import load_blocked_groups

V5 = ROOT / "outputs/experiments/dual_v5"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"


def test_v5_ensemble_checkpoints_and_forward():
    assert (V5 / "ssl_encoder_v5.pth").is_file()
    for name, branch in (("motion_tcn_v5_surface.pth", "surface"), ("motion_tcn_v5_aerial.pth", "aerial")):
        p = V5 / name
        assert p.is_file()
        model, ckpt = load_tcn_checkpoint(p, device="cpu")
        assert isinstance(model, MotionEnsemble)
        assert len(model.members) == 3
        assert ckpt["branch"] == branch
        assert ckpt["ensemble_size"] == 3
        assert len(ckpt["member_sha256"]) == 3
        assert ckpt["diagnostic_only"] is True
        x = torch.randn(2, 16, 32)
        m = torch.ones(2, 16, dtype=torch.bool)
        with torch.no_grad():
            wl, fl = model(x, m)
        assert tuple(wl.shape) == (2, 2) and tuple(fl.shape) == (2, 16, 2)
        assert torch.isfinite(wl).all() and torch.isfinite(fl).all()


def test_v5_report_parity_and_zero_leakage():
    rep_p = V5 / "experiment_report.json"
    assert rep_p.is_file()
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["diagnostic_only"] is True
    assert rep["thresholds_tuned_on_regression"] is False
    assert rep["parity_max_abs_diff"]["motion_v5"] < 5e-4
    assert rep["parity_max_abs_diff"]["semantic_v4"] < 5e-4
    assert rep["ssl_pretraining"]["best_val_loss"] < rep["ssl_pretraining"]["initial_val_loss"]
    assert rep["ssl_pretraining"]["max_group_share"] <= 0.1501

    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    blk_g = set(load_blocked_groups()) | set(prot["group"])
    _, ckpt = load_tcn_checkpoint(V5 / "motion_tcn_v5_surface.pth", device="cpu")
    assert all(identity(g) not in blk_g for g in ckpt["training_groups"])
