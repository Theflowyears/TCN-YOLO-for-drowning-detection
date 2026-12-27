"""八维尺度不变运动学特征（Task 5）—— 与原仓库 Task 5（qoder 实现）逐维同口径。

维度（KINEMATICS_NAMES）：dx, dy, speed, accel, log_area_rate, aspect_jitter,
vertical_position, frame_gap。

硬约束（评审已定 + C 契约）：
- ``frame_gap`` 用**真实帧号差**（下限 1），编码缺席；**无 hit_ratio 维**（评审否决项）；
- 尺度不变由**输入坐标已按帧宽高归一化**实现（make_windows 的输入契约），
  本函数不做归一化 —— 放大框尺寸不改变 log_area_rate 的分布；
- 「首步差分为 0」只对**轨迹真正的第一帧**成立：本函数必须接收整条轨迹序列
  （make_windows 预计算），**不得逐窗口调用** —— 否则每个窗口首帧都会被置零，
  把缺陷 2 的假平滑重新制造出来（qoder 步骤14 实测：168 窗口首帧置零，
  其中 37 个真实运动样本被谎报为"无运动"）；
- accel 约定：index 1 的唯一历史速度是 index 0 被置零的伪速度，|v1-0| 并非真实
  加速度而是起点人造冲量，故该步 accel 记 0（previous_velocity 以 None 表示
  「尚无被测速度」）；
- 纯 stdlib 实现（math），无 numpy 依赖；``kinematic_features`` 提供 numpy 包装。
"""
from __future__ import annotations

import math

KINEMATICS_NAMES: list[str] = [
    "dx",
    "dy",
    "speed",
    "accel",
    "log_area_rate",
    "aspect_jitter",
    "vertical_position",
    "frame_gap",
]
KINEMATICS_DIM = len(KINEMATICS_NAMES)

_EPS = 1e-9


def _center_x(bbox):
    return (bbox[0] + bbox[2]) / 2.0


def _center_y(bbox):
    return (bbox[1] + bbox[3]) / 2.0


def _area(bbox):
    return max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), _EPS)


def _aspect(bbox):
    height = max(bbox[3] - bbox[1], _EPS)
    return (bbox[2] - bbox[0]) / height


def kinematics(bboxes, frame_indices) -> list[list[float]]:
    """逐时间步的尺度不变运动学；bboxes 为归一化坐标序列（整条轨迹）。

    一阶差分（dx/dy/speed/log_area_rate/aspect_jitter/frame_gap）需要 1 个历史
    样本，二阶差分（accel）需要 2 个；无前值的步按上述约定记 0。
    """
    if len(bboxes) != len(frame_indices):
        raise ValueError("bboxes and frame_indices must be the same length")
    rows: list[list[float]] = []
    previous_velocity: tuple[float, float] | None = None
    for index, bbox in enumerate(bboxes):
        if index == 0:
            rows.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, _center_y(bbox), 0.0])
            continue
        gap = max(frame_indices[index] - frame_indices[index - 1], 1)
        previous = bboxes[index - 1]
        dx = (_center_x(bbox) - _center_x(previous)) / gap
        dy = (_center_y(bbox) - _center_y(previous)) / gap
        speed = math.hypot(dx, dy)
        if previous_velocity is None:
            accel = 0.0
        else:
            accel = math.hypot(dx - previous_velocity[0], dy - previous_velocity[1])
        log_area_rate = math.log(_area(bbox) / _area(previous)) / gap
        aspect_jitter = abs(_aspect(bbox) - _aspect(previous))
        previous_velocity = (dx, dy)
        rows.append(
            [dx, dy, speed, accel, log_area_rate, aspect_jitter, _center_y(bbox), float(gap)]
        )
    return rows


def kinematic_features(bboxes, frame_indices):
    """numpy 包装（脚手架签名兼容）：shape=(N, KINEMATICS_DIM)。"""
    import numpy as np  # 延迟导入：本模块本体只需 stdlib

    return np.asarray(kinematics(bboxes, frame_indices), dtype=float)
