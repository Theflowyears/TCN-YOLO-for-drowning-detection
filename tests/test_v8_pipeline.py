"""Verification tests for dual_v8 anti-forgetting YOLO replay10k & multi-water TCN/Joint."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.temporal.tcn import MotionEnsemble, load_tcn_checkpoint

V8_YOLO = ROOT / "outputs/experiments/dual_v8/yolo_replay10k"
V8_MW = ROOT / "outputs/experiments/dual_v8/multi_water"


def test_v8_yolo_replay10k_report_and_isolation():
    assert (V8_YOLO / "run/weights/best.pt").is_file()
    rep = json.loads((V8_YOLO / "yolo_ft_report.json").read_text(encoding="utf-8"))
    assert rep["split"]["replay_images"] >= 10000
    assert set(rep["split"]["train_drowning_stems"]).isdisjoint(rep["split"]["val_drowning_stems"])
    for stage in ("before", "after"):
        assert set(rep[stage]["standard"].keys()) == {"val_surface", "val_aerial", "val_external"}
        assert rep[stage]["unseen_drowning"]["total_gt_boxes"] > 0


def test_v8_multi_water_checkpoints_and_report():
    for vw in ("surface", "aerial"):
        m, _ = load_tcn_checkpoint(V8_MW / f"motion_tcn_v8_{vw}.pth", device="cpu")
        assert isinstance(m, MotionEnsemble) and len(m.members) == 3
    assert (V8_MW / "semantic_v8.pth").is_file()

    rep = json.loads((V8_MW / "experiment_report.json").read_text(encoding="utf-8"))
    assert rep["thresholds_tuned_on_regression"] is False
    assert rep["parity_max_abs_diff"]["motion_v8"] < 5e-4
    assert rep["parity_max_abs_diff"]["semantic_v8"] < 5e-4
    assert len(rep["oof_by_water_condition"]) >= 2
    assert len(rep["bootstrap_ci_95_balanced_841"]["V8_joint_70_30_C1"]["auroc_ci95"]) == 2
