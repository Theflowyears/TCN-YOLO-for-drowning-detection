"""无类别锁几何关联 + 最优指派（Task 1；与原仓库 association.py 同口径）。

- 关联只用几何量（IoU / 外推中心 / 面积比），**不锁类别**：类别变化是溺水判定
  信号，不得作为关联拒绝条件；
- 指派用最优（scipy Hungarian），不做贪心；
- 外推位移按盒尺寸限幅，陈旧速度不得否决与上一帧位置重合的检测；
- 已知缓修遗留（原仓库 §6）：gap=4 时陌生人框可优于目标原位延续 —— max-IoU
  门控固有性质，交给 EMA 速度与 ``id_switch_rate`` 用数据裁决，不在此加补丁。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import Detection, Box, centroid, iou

# gate 以下单元的代价哨兵。必须有限：整行/整列都是 inf 时 scipy 直接抛
# 「cost matrix is infeasible」，而 gate 之上无候选正是这种整行退化。有限大数
# 总能得到解，多余配对由 assign 的事后过滤剔除。
_SENTINEL = 1e6


@dataclass(frozen=True)
class MotionState:
    bbox: Box
    velocity: tuple[float, float] = (0.0, 0.0)
    last_index: int = 0


def _area(bbox: Box) -> float:
    return max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1e-12)


def match_score(
    track: MotionState,
    det: Detection,
    frame_index: int,
    *,
    w_iou: float = 0.6,
    w_vel: float = 0.25,
    w_area: float = 0.15,
    sigma_v: float = 0.6,
    sigma_a: float = 0.35,
    min_iou: float = 0.05,
    max_extrapolation: float = 1.0,
    max_area_ratio: float | None = None,
) -> float:
    """几何一致性打分；刻意不含 class_id（spec §3.1，修缺陷 1）。

    IoU 取「静止框」与「外推框」两者的较大值：只用外推框会把否决权完全交给
    速度估计，一帧溅水污染的旧速度就能让紧贴真实位置的检测得 0 分。
    """
    gap = max(frame_index - track.last_index, 1)
    width = max(det.bbox[2] - det.bbox[0], 1e-6)
    height = max(det.bbox[3] - det.bbox[1], 1e-6)
    box_scale = math.sqrt(max(width * height, 1e-12))
    limit = max_extrapolation * box_scale
    raw_dx = track.velocity[0] * gap
    raw_dy = track.velocity[1] * gap
    raw_norm = math.hypot(raw_dx, raw_dy)
    shrink = min(1.0, limit / raw_norm) if raw_norm > 0 else 1.0
    cx, cy = centroid(det.bbox)
    predicted = (
        track.bbox[0] + raw_dx * shrink,
        track.bbox[1] + raw_dy * shrink,
        track.bbox[2] + raw_dx * shrink,
        track.bbox[3] + raw_dy * shrink,
    )
    overlap = max(iou(track.bbox, det.bbox), iou(predicted, det.bbox))
    if overlap < min_iou:
        return 0.0
    px, py = centroid(predicted)
    distance = math.hypot(cx - px, cy - py)
    velocity_term = math.exp(-(distance / box_scale) / sigma_v)
    ratio = math.log(_area(det.bbox) / _area(track.bbox))
    if max_area_ratio is not None and abs(ratio) > math.log(max_area_ratio):
        return 0.0
    area_term = math.exp(-abs(ratio) / sigma_a)
    return w_iou * overlap + w_vel * velocity_term + w_area * area_term


def assign(
    tracks: list[MotionState],
    detections: list[Detection],
    frame_index: int,
    *,
    gate: float,
    **weights,
) -> list[tuple[int, int]]:
    if not tracks or not detections:
        return []
    matrix = np.zeros((len(tracks), len(detections)), dtype=np.float64)
    for i, track in enumerate(tracks):
        for j, det in enumerate(detections):
            matrix[i, j] = match_score(track, det, frame_index, **weights)
    cost = np.where(matrix >= gate, -matrix, _SENTINEL)
    rows, cols = linear_sum_assignment(cost)
    # sentinel 只引导偏好，不可信赖：列数 >= 行数时每一行都必须配出一列，
    # 整行 gate 以下的轨迹仍会被配上某个 sentinel 单元。事后过滤才是门控保证。
    pairs = [
        (int(r), int(c))
        for r, c in zip(rows, cols)
        if matrix[r, c] >= gate
    ]
    return sorted(pairs)
