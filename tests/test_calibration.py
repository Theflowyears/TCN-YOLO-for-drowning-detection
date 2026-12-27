"""Task 10：温度缩放 + 误报预算阈值（已实现，C-10 契约）。

锁定要点：
- fit_temperature 降低验证 NLL（欠置信 logits → T < 1 且 NLL 改善）；
- fit_yolo_temperature 把产物写入 json（键面：temperature/n/fitted_on/objective/
  input/note），且与 fit_temperature(logit(conf)) 一致 —— YOLO 支温度独立落盘，
  不进 TCN checkpoint；
- threshold_for_false_alarm_budget 满足给定误报预算（超阈样本数 ≤ 预算）；
- 输入校验完整（空/长度不一致/非法区间 → ValueError）。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from drone_rescue.calibration import (
    _logit,
    fit_temperature,
    fit_yolo_temperature,
    threshold_for_false_alarm_budget,
)


def _synthetic_logits(n=2000, scale=0.5, seed=7):
    """欠置信 logits：真实间隔被 scale 压扁（scale<1 → 欠置信 → T≈scale）。

    标签必须按 Bernoulli(sigmoid(z)) **采样**——确定性阈值标签下最优温度会滑向
    网格下界（T→0 让 p 变成阶跃函数，NLL→0），概率校准无从谈起。
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=n)
    p_true = 1.0 / (1.0 + np.exp(-z))
    y = (rng.random(n) < p_true).astype(float)
    return scale * z, y, z


def test_fit_temperature_reduces_nll():
    """欠置信 logits（scale=0.5）→ 拟合 T ≈ 0.5，且 NLL 下降。"""
    from drone_rescue.calibration import _nll

    scaled, y, z = _synthetic_logits()
    t = fit_temperature(scaled, y)
    assert t == pytest.approx(0.5, abs=0.15)
    assert _nll(scaled, y, t) < _nll(scaled, y, 1.0)


def test_yolo_calibration_json_written_to_manifests(tmp_path):
    """YOLO 支温度写入 json（键面锁定），且与 fit_temperature(logit(conf)) 一致。"""
    rng = np.random.default_rng(11)
    conf = np.clip(rng.normal(0.7, 0.15, size=300), 0.01, 0.99)
    labels = (rng.random(300) < conf).astype(float)

    out = tmp_path / "manifests" / "yolo_calibration.json"
    payload = fit_yolo_temperature(conf, labels, out)

    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data) == {"temperature", "n", "fitted_on", "objective", "input", "note"}
    assert data["temperature"] == pytest.approx(payload["temperature"])
    assert data["n"] == 300
    assert data["temperature"] > 0
    expected = fit_temperature(_logit(conf), labels)
    assert data["temperature"] == pytest.approx(expected)


def test_threshold_meets_false_alarm_budget():
    """预算 5 次/小时、100 次机会 → 阈值 ≈ 95 分位，超阈样本数 ≤ 5。"""
    scores = [0.01 * i for i in range(1, 101)]
    threshold = threshold_for_false_alarm_budget(scores, budget_per_hour=5, duration_hours=1.0)
    assert threshold == pytest.approx(0.95, abs=0.01)
    exceed = sum(1 for s in scores if s > threshold)
    assert exceed <= 5


def test_invalid_inputs_raise():
    """空/长度不一致/非法区间/非 0-1 标签 → ValueError。"""
    with pytest.raises(ValueError):
        fit_temperature([0.1, 0.2], [1])
    with pytest.raises(ValueError):
        fit_temperature([], [])
    with pytest.raises(ValueError):
        fit_temperature([0.1], [2])
    with pytest.raises(ValueError):
        fit_yolo_temperature([1.5, 0.2], [1, 0], "out.json")
    with pytest.raises(ValueError):
        threshold_for_false_alarm_budget([], budget_per_hour=5)
    with pytest.raises(ValueError):
        threshold_for_false_alarm_budget([0.5], budget_per_hour=-1)
