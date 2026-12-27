"""Verification tests for dual_v7 retraining & group-isolated YOLO drowning fine-tuning."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.temporal.normality import load_normality_checkpoint
from drone_rescue.temporal.tcn import MotionEnsemble, load_tcn_checkpoint

V7 = ROOT / "outputs/experiments/dual_v7"
YOLO_FT = V7 / "yolo_drowning_ft"


def test_v7_checkpoints_and_report_integrity():
    assert (V7 / "ssl_encoder_v7.pth").is_file()
    for vw in ("surface", "aerial"):
        m, _ = load_tcn_checkpoint(V7 / f"motion_tcn_v7_{vw}.pth", device="cpu")
        assert isinstance(m, MotionEnsemble) and len(m.members) == 3
    n_mod, _ = load_normality_checkpoint(V7 / "normality_v7.pth", device="cpu")
    assert n_mod is not None
    assert (V7 / "semantic_v7.pth").is_file()

    rep = json.loads((V7 / "experiment_report.json").read_text(encoding="utf-8"))
    assert rep["thresholds_tuned_on_regression"] is False
    assert rep["parity_max_abs_diff"]["motion_v7"] < 5e-4
    assert rep["parity_max_abs_diff"]["semantic_v7"] < 5e-4
    assert rep["ssl_pool"]["zero_r1_r6_frame_overlap"] is True
    assert rep["ssl_pool"]["max_group_share"] <= 0.1501
    assert rep["splits_summary"]["meets_15pct_rule"] is True
    assert len(rep["bootstrap_ci_95_balanced_841"]["V7c_ssl_3seed_C0"]["auroc_ci95"]) == 2
    assert len(rep["regression_23seg_v7"]) == 4


def test_v7_yolo_ft_report_and_group_isolation():
    assert (YOLO_FT / "run/weights/best.pt").is_file()
    rep = json.loads((YOLO_FT / "yolo_ft_report.json").read_text(encoding="utf-8"))
    tr_stems = set(rep["split"]["train_drowning_stems"])
    va_stems = set(rep["split"]["val_drowning_stems"])
    assert tr_stems and va_stems
    assert tr_stems.isdisjoint(va_stems)
    for stage in ("before", "after"):
        assert set(rep[stage]["standard"].keys()) == {"val_surface", "val_aerial", "val_external"}
        assert rep[stage]["unseen_drowning"]["total_gt_boxes"] > 0
