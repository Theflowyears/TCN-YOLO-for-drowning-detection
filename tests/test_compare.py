"""Task 16：新旧模型配对比较的判定边界。"""
from __future__ import annotations

import pytest

from drone_rescue.evaluation.compare import (
    compare_models,
    validate_checkpoint_metadata,
)


def test_old_checkpoint_without_dilations_is_rejected_loudly():
    with pytest.raises(ValueError, match="dilations"):
        validate_checkpoint_metadata({"state_dict": {}})
    with pytest.raises(ValueError, match="state_dict"):
        validate_checkpoint_metadata({"dilations": [1, 2, 4]})


def test_identical_models_cannot_claim_improvement():
    records = [
        {"group": f"v{index // 3}", "baseline": 0.5 + index * 0.01,
         "candidate": 0.5 + index * 0.01}
        for index in range(9)
    ]
    result = compare_models(records, n_boot=500, seed=3)
    assert result["verdict"] == "not_proven"
    assert result["claim_allowed"] is False
    assert result["delta_mean"] == 0.0


def test_consistent_candidate_improvement_is_proven():
    records = [
        {"group": f"v{index // 3}", "baseline": 0.5, "candidate": 0.7}
        for index in range(9)
    ]
    result = compare_models(records, n_boot=500, seed=3)
    assert result["verdict"] == "improvement"
    assert result["claim_allowed"] is True
    assert result["ci_low"] > 0
