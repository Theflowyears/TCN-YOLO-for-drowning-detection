"""Verification tests for the 3 resolved R1-R6 dataset & algorithm limitations."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.temporal.normality import low_motion_indicator
from drone_rescue.training.group_balance import (
    build_stratified_group_folds,
    select_balanced_indices,
)

SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
SAFE_PACK = SUP / "round6_user/yolo_drowning_safe_pack"


def test_group_balance_helpers_protect_minority_roles_and_cap_majority():
    groups = ["g1"] * 10 + ["g2"] * 4
    roles = ["pos"] * 8 + ["neg"] * 2 + ["pos"] * 4
    keys = [f"k{i:02d}" for i in range(14)]
    sel = select_balanced_indices(groups, roles, order_keys=keys, cap_per_group=5)
    assert len(sel) == 9  # 5 from g1 + 4 from g2
    g1_roles = [roles[i] for i in sel if groups[i] == "g1"]
    assert g1_roles.count("neg") == 2  # minority role protected in full
    assert g1_roles.count("pos") == 3

    y = [1 if r == "pos" else 0 for r in roles]
    g_many = [f"g{i}" for i in range(10) for _ in range(5)]
    y_many = [1 if i % 2 == 0 else 0 for i in range(10) for _ in range(5)]
    folds = build_stratified_group_folds(g_many, y_many, n_folds=5)
    assert folds["meets_15pct_rule"] is True
    assert folds["max_train_group_share"] <= 0.15


@pytest.mark.skipif(not (SUP / "r1_r6_balanced_splits.json").is_file(), reason="requires local private dataset artifacts (not redistributed)")
def test_r1_r6_balanced_splits_artifact():
    p = SUP / "r1_r6_balanced_splits.json"
    assert p.is_file()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["cap_per_group"] == 40
    assert data["all_count"] == 1292
    assert data["five_fold_balance_capped"]["meets_15pct_rule"] is True
    assert data["five_fold_balance_capped"]["max_train_group_share"] <= 0.15
    assert len(data["selected_indices"]) == data["balanced_count"]
    assert len(data["fold_of_group"]) == 93


@pytest.mark.skipif(not (SAFE_PACK / "dataset_patch.yaml").is_file(), reason="requires local private dataset artifacts (not redistributed)")
def test_yolo_drowning_safe_pack_integrity():
    assert (SAFE_PACK / "dataset_patch.yaml").is_file()
    sum_p = SAFE_PACK / "safe_pack_summary.json"
    assert sum_p.is_file()
    s = json.loads(sum_p.read_text(encoding="utf-8"))
    assert s["pseudo_positive_boxes"] == 0
    assert s["holdout_overlap"] == 0
    assert s["full_masked_images"] == 1080
    assert s["crop_images"] > 0

    for sub in ("full_masked/labels", "crops/labels"):
        lbls = sorted((SAFE_PACK / sub).glob("*.txt"))
        assert len(lbls) > 0
        sample = lbls[:20] + lbls[-20:]
        for lp in sample:
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) >= 1
            for ln in lines:
                parts = ln.split()
                assert parts[0] == "0" and len(parts) == 5
                cx, cy, bw, bh = map(float, parts[1:])
                assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
                assert 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0


@pytest.mark.skipif(not (SUP / "tcn_motion_dataset.pt").is_file(), reason="requires local private dataset artifacts (not redistributed)")
def test_wave_invariant_low_motion_on_real_r6_windows():
    tcn = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    x = tcn["x"]
    m = tcn["mask"]
    groups = tcn["groups"]
    y = tcn["y"].numpy()

    is_low, _ = low_motion_indicator(x, m)
    low_np = is_low.numpy().astype(bool)

    idx_ud04 = np.array([(g == "user_drowning:ud_04" and int(l) == 1) for g, l in zip(groups, y)])
    idx_ud07 = np.array([(g == "user_drowning:ud_07" and int(l) == 1) for g, l in zip(groups, y)])
    assert idx_ud04.any() and idx_ud07.any()
    assert float(low_np[idx_ud04].mean()) >= 0.50
    assert float(low_np[idx_ud07].mean()) <= 0.15
