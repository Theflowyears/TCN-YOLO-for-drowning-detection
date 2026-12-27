"""温度缩放 + 误报预算阈值（Task 10，C-10 契约）—— 纯 numpy/stdlib。

硬约束：
- **双支都要校**：TCN 支（logits → sigmoid(logit/T)）与 YOLO 支各自拟合温度。
  融合式 ``w·logit(p_tcn_cal) + (1-w)·logit(conf_cal)`` 的前提是两支可比；检测置信度
  未经校准且被类别不平衡系统性抬高（窗口级先验 77%），不校它就把偏差带进融合。
  缺时序证据时取 ``logit(conf_cal)``（不是 ``(1-w)·logit(conf)``，只有一支时丢 w
  会改变打分尺度）；该退化只在 legacy 候选集已被溺水类门控时允许。
- YOLO 支校完写 ``data/manifests/yolo_calibration.json`` —— Task 14 管线从这里读，
  **不放进 TCN checkpoint**（原计划的 ``getattr(self.tcn, "yolo_temperature", 1.0)``
  永远读不到，那一侧永远是 1.0）；
- checkpoint 里现有的 ``threshold=0.5`` 是全项目从未被读的**死元数据**；新契约下
  生效阈值来自本模块的误报预算（或校准产物），不是 checkpoint；
- 阈值由误报预算推出：假设每个 score 是一次独立告警判定机会，每小时允许
  ``budget_per_hour`` 次误报 → 取 ``(1 - budget·duration/len(scores))`` 分位；
- 拟合目标 NLL，网格 + 局部细化（确定性，无随机性）；
- 纯 numpy/stdlib，不依赖 torch。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_EPS = 1e-7
DEFAULT_BOUNDS = (0.05, 20.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _as_labels(labels: np.ndarray) -> np.ndarray:
    y = np.asarray(labels, dtype=float)
    if y.size == 0 or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels 必须是非空 0/1 序列")
    return y


def _nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    p = np.clip(_sigmoid(logits / temperature), _EPS, 1.0 - _EPS)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def fit_temperature(logits, labels) -> float:
    """NLL 最小化拟合温度 T（TCN 支）：p_cal = sigmoid(logits / T)。"""
    z = np.asarray(logits, dtype=float)
    y = _as_labels(labels)
    if z.shape != y.shape:
        raise ValueError("logits 与 labels 长度必须一致")

    grid = np.geomspace(DEFAULT_BOUNDS[0], DEFAULT_BOUNDS[1], 60)
    best = float(grid[int(np.argmin([_nll(z, y, t) for t in grid]))])
    fine = np.linspace(
        max(best * 0.5, DEFAULT_BOUNDS[0]), min(best * 2.0, DEFAULT_BOUNDS[1]), 400
    )
    return float(fine[int(np.argmin([_nll(z, y, t) for t in fine]))])


def calibrate_probabilities(probabilities, temperature: float) -> np.ndarray:
    """概率数组经温度缩放：p_cal = sigmoid(logit(p) / T)。"""
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    return _sigmoid(_logit(probabilities) / temperature)


def fit_yolo_temperature(detections, labels, out_path: Path | str) -> dict:
    """拟合 YOLO 支温度并落盘 json（Task 14 管线消费，不进 TCN checkpoint）。

    ``detections`` 为 val 上的检测置信度（0..1）；温度作用在其 logit 上：
    ``conf_cal = sigmoid(logit(conf) / T)``。
    """
    conf = np.asarray(detections, dtype=float)
    if conf.size == 0 or conf.min() < 0.0 or conf.max() > 1.0:
        raise ValueError("detections 必须是非空 0..1 置信度序列")
    y = _as_labels(labels)
    if conf.shape != y.shape:
        raise ValueError("detections 与 labels 长度必须一致")

    temperature = fit_temperature(_logit(conf), y)
    payload = {
        "temperature": float(temperature),
        "n": int(conf.size),
        "fitted_on": "val",
        "objective": "nll",
        "input": "yolo_confidence_logits",
        "note": "conf_cal = sigmoid(logit(conf) / temperature)",
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def threshold_for_false_alarm_budget(
    scores, budget_per_hour: float, duration_hours: float = 1.0
) -> float:
    """按误报预算取分位阈值。

    假设每个 score 是一次独立告警判定机会；时长 ``duration_hours`` 内共
    ``len(scores)`` 次机会，允许 ``budget_per_hour × duration_hours`` 次误报 →
    阈值取 ``(1 - 允许/机会)`` 分位。**生效阈值以此为准，不读 checkpoint 死元数据**。
    """
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        raise ValueError("scores 不能为空")
    if budget_per_hour <= 0 or duration_hours <= 0:
        raise ValueError("budget_per_hour 与 duration_hours 必须为正")

    allowed = budget_per_hour * duration_hours
    q = 1.0 - allowed / float(s.size)
    q = min(max(q, 0.0), 1.0 - 1e-9)
    return float(np.quantile(s, q))
