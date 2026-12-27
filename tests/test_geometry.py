"""Task 3：叶子几何模块。

静态守卫（现在就生效）：geometry.py 不得 import 包内任何模块（含相对导入）——
原仓库缺陷 1 的教训：tracking 内部成环。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from drone_rescue.tracking.geometry import centroid, centroid_distance, iou

GEOMETRY_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "drone_rescue" / "tracking" / "geometry.py"
)


def test_geometry_is_leaf_module():
    """geometry 必须是叶子：不允许任何包内 import。"""
    tree = ast.parse(GEOMETRY_PATH.read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            offenders += [a.name for a in node.names if a.name.split(".")[0] == "drone_rescue"]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or (node.module or "").startswith("drone_rescue"):
                offenders.append(node.module or "<relative import>")
    assert not offenders, f"geometry.py 必须是叶子模块，发现包内导入: {offenders}"


def test_iou_identical_boxes_is_one():
    box = (0.1, 0.1, 0.3, 0.3)
    assert iou(box, box) == pytest.approx(1.0)
    assert iou(box, (0.5, 0.5, 0.7, 0.7)) == 0.0


def test_centroid_distance_matches_manual():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (4.0, 3.0, 14.0, 13.0)
    assert centroid(a) == (5.0, 5.0)
    assert centroid_distance(a, b) == pytest.approx(5.0)
