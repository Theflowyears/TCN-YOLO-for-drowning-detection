"""Task 5：八维尺度不变运动学（已实现，与原仓库 Task 5 同口径）。

锁定要点：
- 维度恰为 8 且名称表一致（dx/dy/speed/accel/log_area_rate/aspect_jitter/
  vertical_position/frame_gap）；
- frame_gap 来自真实帧号差：帧 [0,7] 的 gap=7，且 dx 按真实 gap 归一（不是全 1）；
- **无 hit_ratio 维**（评审否决项，加回来即打回）；
- 尺度不变：输入为归一化坐标时，等比放大框尺寸不改变 log_area_rate；
- 匀速轨迹 accel=0（index 1 的伪速度约定）；
- 长度不匹配 → ValueError。
"""
from __future__ import annotations

import pytest

from drone_rescue.temporal.kinematics import (
    KINEMATICS_DIM,
    KINEMATICS_NAMES,
    kinematic_features,
    kinematics,
)


def _box(x, y=0.5, w=0.2, h=0.2):
    return (x, y - h / 2, x + w, y + h / 2)


def test_output_dim_is_eight():
    """特征维度恰为 8，名称表一致。"""
    assert len(KINEMATICS_NAMES) == KINEMATICS_DIM == 8
    rows = kinematics([_box(0.1), _box(0.12)], [0, 1])
    assert len(rows) == 2 and all(len(r) == KINEMATICS_DIM for r in rows)
    arr = kinematic_features([_box(0.1), _box(0.12)], [0, 1])
    assert arr.shape == (2, KINEMATICS_DIM)


def test_frame_gap_uses_real_frame_numbers():
    """gap 用真实帧号差：帧 [0,7] → frame_gap=7.0，dx 按真实 gap 归一。"""
    rows = kinematics([_box(0.1), _box(0.12)], [0, 7])
    assert rows[1][KINEMATICS_NAMES.index("frame_gap")] == pytest.approx(7.0)
    assert rows[1][KINEMATICS_NAMES.index("dx")] == pytest.approx(0.02 / 7)


def test_hit_ratio_must_not_exist():
    """评审否决项：hit_ratio 不得出现在特征里（与掩码冗余）。"""
    assert not any("hit" in name.lower() for name in KINEMATICS_NAMES)


def test_scale_invariance_with_normalized_coords():
    """归一化坐标下等比放大框尺寸，log_area_rate 不变（尺度不变由输入归一化保证）。"""
    small = [_box(0.1, w=0.05, h=0.05), _box(0.1, w=0.10, h=0.10)]
    large = [_box(0.1, w=0.20, h=0.20), _box(0.1, w=0.40, h=0.40)]
    a = kinematics(small, [0, 1])[1][KINEMATICS_NAMES.index("log_area_rate")]
    b = kinematics(large, [0, 1])[1][KINEMATICS_NAMES.index("log_area_rate")]
    assert a == pytest.approx(b, abs=1e-9)


def test_constant_velocity_has_zero_acceleration():
    """匀速轨迹 accel=0（index 1 的伪速度约定：起点人造冲量不记为加速度）。"""
    boxes = [_box(0.1 + 0.02 * i) for i in range(5)]
    rows = kinematics(boxes, list(range(5)))
    assert rows[1][KINEMATICS_NAMES.index("dx")] == pytest.approx(0.02, abs=1e-9)
    assert rows[1][KINEMATICS_NAMES.index("accel")] == pytest.approx(0.0, abs=1e-9)
    assert rows[3][KINEMATICS_NAMES.index("accel")] == pytest.approx(0.0, abs=1e-9)


def test_mismatched_lengths_rejected():
    """长度不匹配 → ValueError。"""
    with pytest.raises(ValueError):
        kinematics([_box(0.1), _box(0.2)], [0])
