"""Task 12/13：积分制告警状态机（已实现，含 I2 裁定契约：cap + reset_below + 发射归零）。

锁定要点：
- 积分制：命中 +1 但 cap = min_credit；死区（reset_below ≤ score < threshold）按帧衰减；
  score < reset_below 硬清零（事件明确结束）；发射后 credit 归 0（qoder 步骤20 裁定）；
- 发射受 min_length 约束（缺陷 7 延迟地板：改发射起点，只改 prune 无效）；
- cooldown 以秒为单位按 fps 折算成帧差；
- 多轨迹积分互相独立。
"""
from __future__ import annotations

import pytest

from drone_rescue.alerts import AlertStateMachine


def _machine(**kw) -> AlertStateMachine:
    defaults = dict(
        threshold=0.65, min_credit=2.0, decay_per_frame=0.05,
        cooldown=2.0, min_length=4, reset_below=0.4, fps=10.0,
    )
    defaults.update(kw)
    return AlertStateMachine(**defaults)


def test_credit_survives_single_dead_zone_frame():
    """死区单帧不清空累计（漏积分消死区，缺陷 5）：[命中, 死区, 命中, 命中] 发射。"""
    m = _machine(min_credit=2.0, min_length=1, cooldown=0.0)
    assert not m.update(1, 0.8, 0)   # 1.00
    assert not m.update(1, 0.5, 1)   # 0.95 —— 死区衰减，不是归零
    assert not m.update(1, 0.8, 2)   # min(1.95, 2.0)
    assert m.update(1, 0.8, 3)       # 达 2.0 → 发射


def test_dead_zone_frames_decay_instead_of_reset():
    """死区帧按 decay_per_frame 衰减而非归零。"""
    m = _machine(min_credit=50.0, min_length=1, cooldown=0.0, decay_per_frame=0.5)
    m.update(1, 0.8, 0)  # 1.0
    m.update(1, 0.8, 1)  # 2.0
    m.update(1, 0.5, 2)  # 1.5
    m.update(1, 0.5, 3)  # 1.0
    assert m.credit(1) == 1.0


def test_below_reset_below_hard_clears():
    """score < reset_below → 硬清零（事件明确结束，I2 裁定）。"""
    m = _machine(min_credit=50.0, min_length=1, cooldown=0.0)
    m.update(1, 0.8, 0)  # 1.0
    m.update(1, 0.8, 1)  # 2.0
    m.update(1, 0.1, 2)  # < 0.4 → 0
    assert m.credit(1) == 0.0


def test_credit_capped_at_min_credit():
    """上限即 min_credit：无冷却发射可能时积分封顶（I2 裁定）。"""
    m = _machine(min_credit=3.0, min_length=999, cooldown=1e9)
    for f in range(10):
        m.update(1, 0.9, f)
    assert m.credit(1) == 3.0


def test_emit_resets_credit():
    """发射后 credit 归 0 重新累计（I2 裁定）。"""
    m = _machine(min_credit=2.0, min_length=1, cooldown=1e9)
    assert not m.update(1, 0.9, 0)   # 1.0
    assert m.update(1, 0.9, 1)       # 2.0 → 发射
    assert m.credit(1) == 0.0


def test_no_emit_before_min_length():
    """min_length 之前不得发射（缺陷 7 延迟地板：改发射起点，只改 prune 无效）。"""
    m = _machine(min_credit=1.0, min_length=4, cooldown=0.0)
    assert not m.update(1, 0.9, 0)
    assert not m.update(1, 0.9, 1)
    assert not m.update(1, 0.9, 2)   # credit 已达 cap 1.0 ≥ 1.0，但 seen=3 < 4
    assert m.update(1, 0.9, 3)       # seen=4 → 发射


def test_cooldown_still_applies():
    """cooldown 以秒为单位按 fps 折算成帧差。"""
    m = _machine(min_credit=1.0, min_length=1, cooldown=2.0, fps=10.0)  # 冷却 20 帧
    assert m.update(1, 0.9, 0)
    assert not m.update(1, 0.9, 5)
    assert not m.update(1, 0.9, 19)
    assert m.update(1, 0.9, 20)


def test_tracks_are_independent():
    """多轨迹积分/计数互相独立。"""
    m = _machine(min_credit=50.0, min_length=1, cooldown=0.0)
    m.update(1, 0.8, 0)
    m.update(2, 0.8, 0)
    m.update(1, 0.8, 1)
    assert m.credit(1) == 2.0
    assert m.credit(2) == 1.0


def test_invalid_reset_below_raises():
    """reset_below 必须 ∈ [0, threshold)。"""
    with pytest.raises(ValueError):
        _machine(reset_below=0.7)
    with pytest.raises(ValueError):
        _machine(reset_below=-0.1)


def test_default_reset_below_matches_the_original_repo():
    """两仓库同名后端必须同默认：0.4（原 0.35 占位已对齐，防止再次漂移）。"""
    from drone_rescue.config import PipelineConfig

    machine = AlertStateMachine(
        threshold=0.65, min_credit=2.0, decay_per_frame=0.05,
        cooldown=2.0, min_length=4,
    )
    assert machine.reset_below == 0.4
    assert PipelineConfig().reset_below == 0.4


def test_pipeline_config_defaults_match_the_original_repo():
    """告警默认值与原仓库 PipelineConfig 对齐，避免同名后端行为分叉。"""
    from drone_rescue.config import PipelineConfig

    cfg = PipelineConfig()
    assert cfg.min_consecutive == 5
    assert cfg.min_credit == 5.0
    assert cfg.credit_decay_per_frame == 0.5
    assert cfg.min_length == 4
    assert cfg.cooldown == 8.0
    assert cfg.threshold == 0.65
    assert cfg.reset_below == 0.4
