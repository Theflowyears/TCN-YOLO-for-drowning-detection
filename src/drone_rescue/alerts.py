"""告警积分状态机（Task 12/13，含 I2 裁定契约）。

契约（qoder 步骤20 对 VISUAL-ISSUES I2 的算法线裁定；cap + 衰减是缺陷 5 修复的两半）：

    risk >= threshold      credit = min(credit + 1, min_credit)   # 上限即 min_credit
    risk <  reset_below    credit = 0                              # 事件明确结束，硬清零
    两者之间（死区）        credit = max(credit - decay_per_frame, 0)
    credit >= min_credit 且过冷却 → 发射，credit 归 0 重新累计

裁定理由：不设上限会把「连续 N 帧」退化成「曾经累计过 N」（v0 实测 78 分的教训）；
冷却期内继续累加是噪声；死区驻留必须靠 cap+衰减一起堵。

其余契约：
- PipelineConfig 的 CLI 字段名仍叫 ``min_consecutive``（契约），构造本状态机时以
  ``min_credit=`` 传入；
- 发射起点 = ``min_length``（轨迹至少存在 min_length 帧才可能发射，缺陷 7）；
- cooldown 以秒为契约单位，内部按 ``cooldown * fps`` 折算为帧差；
- ``reset_below`` 默认 0.4，与原仓库 ``PipelineConfig`` / ``AlertStateMachine``
  一致（2026-10-27 两边对齐；原 0.35 占位已废弃）。改动须两边同步。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AlertStateMachine:
    """积分制告警状态机。``score`` 为融合后的分数（Task 14 的 fused score）。

    门控阈值是 ``threshold``（生效告警阈值）；checkpoint 里的 threshold=0.5 是
    从未被读取的死元数据，与本机无关。
    """

    threshold: float
    min_credit: float
    decay_per_frame: float
    cooldown: float
    min_length: int
    reset_below: float = 0.4
    fps: float = 25.0
    _credit: dict = field(default_factory=dict)
    _last_emit: dict = field(default_factory=dict)
    _seen: dict = field(default_factory=dict)
    _last_frame: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0.0 <= self.reset_below < self.threshold):
            raise ValueError(
                f"reset_below({self.reset_below}) 必须在 [0, threshold={self.threshold}) 内"
            )
        if self.min_credit <= 0 or self.decay_per_frame < 0 or self.fps <= 0:
            raise ValueError("min_credit 必须为正，decay_per_frame 非负，fps 必须为正")

    def update(self, track_id: int, score: float, frame_index: int) -> bool:
        """单帧推进：积分/cap/硬清零/衰减；达 min_credit 且 >= min_length 时发射（含 cooldown）。"""
        if track_id not in self._credit:
            self._credit[track_id] = 0.0
            self._last_emit[track_id] = None
            self._seen[track_id] = 0
        self._seen[track_id] += 1
        self._last_frame[track_id] = frame_index
        if len(self._last_frame) > 512:
            ttl_frames = max(int(self.cooldown * self.fps * 4), int(60.0 * self.fps))
            stale = [tid for tid, lf in self._last_frame.items() if frame_index - lf > ttl_frames]
            for tid in stale:
                self._credit.pop(tid, None)
                self._last_emit.pop(tid, None)
                self._seen.pop(tid, None)
                self._last_frame.pop(tid, None)

        if score >= self.threshold:
            self._credit[track_id] = min(self._credit[track_id] + 1.0, self.min_credit)
        elif score < self.reset_below:
            self._credit[track_id] = 0.0
        else:
            self._credit[track_id] = max(0.0, self._credit[track_id] - self.decay_per_frame)

        can_emit = self._credit[track_id] >= self.min_credit and self._seen[track_id] >= self.min_length
        last = self._last_emit[track_id]
        cooled = last is None or (frame_index - last) >= self.cooldown * self.fps
        if can_emit and cooled:
            self._last_emit[track_id] = frame_index
            self._credit[track_id] = 0.0  # 发射后归零重新累计（I2 裁定）
            return True
        return False

    def credit(self, track_id: int) -> float:
        """当前积分（调试/面板用；量程 [0, min_credit]）。"""
        return self._credit.get(track_id, 0.0)
