"""二分类指标（窗口级 OOF 汇报用）。"""
from __future__ import annotations

import numpy as np


def window_log_likelihood(probabilities, labels, eps: float = 1e-6,
                          group: str | None = None) -> np.ndarray:
    """Return the log probability assigned to each window's true label."""
    where = f" (group {group!r})" if group is not None else ""
    values = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.float64)
    if values.ndim != 1 or values.shape != targets.shape or not values.size:
        raise ValueError(f"probabilities and labels must be aligned nonempty vectors{where}")
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite probability{where}: {values[~np.isfinite(values)].tolist()}")
    if (values < 0).any() or (values > 1).any():
        raise ValueError(f"probability outside [0, 1]{where}: min={values.min()} max={values.max()}")
    bad_labels = targets[(targets != 0) & (targets != 1)]
    if bad_labels.size:
        raise ValueError(f"label outside {{0, 1}}{where}: {bad_labels.tolist()}")
    if not 0 < eps < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    clipped = np.clip(values, eps, 1.0 - eps)
    return np.log(np.maximum(np.where(targets == 1, clipped, 1 - clipped), eps))


def roc_auc(y_true, scores) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    positives = s[y == 1]
    negatives = s[y == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    comparisons = positives[:, None] - negatives[None, :]
    auc = (
        float((comparisons > 0).sum()) + 0.5 * float((comparisons == 0).sum())
    ) / (len(positives) * len(negatives))
    return float(auc)


def binary_metrics(y_true, probabilities, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    predicted = (p >= threshold).astype(int)
    tp = int(((predicted == 1) & (y == 1)).sum())
    fp = int(((predicted == 1) & (y == 0)).sum())
    tn = int(((predicted == 0) & (y == 0)).sum())
    fn = int(((predicted == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / max(len(y), 1),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auc": roc_auc(y, p),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "threshold": float(threshold),
        "n": int(len(y)),
        "positives": int((y == 1).sum()),
        "negatives": int((y == 0).sum()),
    }
