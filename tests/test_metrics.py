"""二分类指标：混淆矩阵与 AUC 的边界。"""
from __future__ import annotations

import math

import pytest

from drone_rescue.evaluation.metrics import binary_metrics, roc_auc


def test_binary_metrics_counts():
    y = [1, 0, 1, 0, 1, 0]
    p = [0.9, 0.8, 0.4, 0.2, 0.6, 0.1]
    result = binary_metrics(y, p, threshold=0.5)
    assert result["confusion"] == {"tp": 2, "fp": 1, "tn": 2, "fn": 1}
    assert result["accuracy"] == pytest.approx(4 / 6)
    assert result["balanced_accuracy"] == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert result["auc"] == pytest.approx(7 / 9)


def test_auc_needs_both_classes():
    assert math.isnan(roc_auc([1, 1, 1], [0.2, 0.3, 0.4]))
    assert math.isnan(roc_auc([0, 0], [0.1, 0.2]))
