"""叶子几何模块（Task 3 教训：必须无包内依赖，否则 tracking 内部成环）。

本文件不得 import 包内任何其他模块 —— tests/test_geometry.py 用 AST 静态守卫检查。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    class_id: int
    bbox: Box
    confidence: float = 1.0


def iou(a: Box, b: Box) -> float:
    """交并比。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)


def centroid(box: Box) -> tuple[float, float]:
    """框中心 (cx, cy)。"""
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def centroid_distance(a: Box, b: Box) -> float:
    """两框质心欧氏距离。"""
    ax, ay = centroid(a)
    bx, by = centroid(b)
    return math.hypot(bx - ax, by - ay)
