"""Task 15：配对分组 bootstrap（已实现，口径见 bootstrap.py docstring，双边共享）。

锁定要点：
- CI 跨 0 → verdict == "not_proven"（唯一允许的「改进」判定路径）；
- 重采样以视频（组）为单位、整组进出（组内 clip 永不被拆散）；
- 固定 seed 结果可复现；输入校验完整。
"""
from __future__ import annotations

import pytest

from drone_rescue.evaluation.bootstrap import paired_grouped_bootstrap


def test_ci_crossing_zero_is_not_proven():
    """混合符号的组间差 → CI 跨 0 → not_proven。"""
    a = [0.5, 0.6, 0.4, 0.55, 0.51, 0.49, 0.5, 0.5, 0.5, 0.52, 0.48, 0.5]
    b = [0.4, 0.5, 0.3, 0.65, 0.61, 0.59, 0.5, 0.5, 0.5, 0.5, 0.52, 0.54]
    groups = ["v1", "v1", "v1", "v2", "v2", "v2", "v3", "v3", "v3", "v4", "v4", "v4"]
    r = paired_grouped_bootstrap(a, b, groups, n_boot=4000, seed=7)
    assert r["verdict"] == "not_proven"
    assert r["ci_low"] <= 0 <= r["ci_high"]


def test_paired_groups_resampled_by_video():
    """整组重采样：两组反向（+0.2 / -0.2）→ CI 必须触及 ±0.2 端点且 not_proven。

    若实现错误地把 clip 打散重采样，CI 会紧贴 0，触及不到组级极值。
    """
    a = [0.7, 0.7, 0.7, 0.3, 0.3, 0.3]
    b = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    groups = ["v1", "v1", "v1", "v2", "v2", "v2"]
    r = paired_grouped_bootstrap(a, b, groups, n_boot=4000, seed=7)
    assert r["verdict"] == "not_proven"
    assert r["ci_low"] < -0.19
    assert r["ci_high"] > 0.19


def test_consistent_improvement_and_regression():
    """全部组同向 → CI 不跨 0，verdict 分别为 improvement / regression。"""
    a = [0.8] * 6
    b = [0.5] * 6
    groups = ["v1", "v1", "v1", "v2", "v2", "v2"]
    up = paired_grouped_bootstrap(a, b, groups, n_boot=2000, seed=3)
    assert up["verdict"] == "improvement"
    assert up["ci_low"] > 0
    down = paired_grouped_bootstrap(b, a, groups, n_boot=2000, seed=3)
    assert down["verdict"] == "regression"
    assert down["ci_high"] < 0


def test_reproducible_with_fixed_seed():
    """固定 seed 两次运行逐位一致。"""
    a = [0.5, 0.6, 0.4, 0.55, 0.7, 0.72, 0.3, 0.32]
    b = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    groups = ["v1", "v1", "v1", "v1", "v2", "v2", "v3", "v3"]
    r1 = paired_grouped_bootstrap(a, b, groups, n_boot=3000, seed=11)
    r2 = paired_grouped_bootstrap(a, b, groups, n_boot=3000, seed=11)
    assert r1 == r2


def test_identical_models_must_not_claim_improvement():
    """C-12：identical models 不得声称 improved（CI 退化为 [0,0] → not_proven）。"""
    scores = [0.5, 0.6, 0.4, 0.55, 0.7, 0.3]
    groups = ["v1", "v1", "v1", "v2", "v2", "v2"]
    r = paired_grouped_bootstrap(scores, scores, groups, n_boot=2000, seed=5)
    assert r["verdict"] == "not_proven"
    assert r["delta_mean"] == 0.0
    assert r["ci_low"] <= 0 <= r["ci_high"]


def test_mismatched_or_empty_inputs_raise():
    """输入校验：长度不一致 / 空序列 / 非法 alpha → ValueError。"""
    with pytest.raises(ValueError):
        paired_grouped_bootstrap([0.5, 0.6], [0.5], ["v1", "v1"])
    with pytest.raises(ValueError):
        paired_grouped_bootstrap([], [], [])
    with pytest.raises(ValueError):
        paired_grouped_bootstrap([0.5], [0.5], ["v1"], alpha=1.5)
