"""三组消融 + 配对 bootstrap（Task 23）。

消融臂：默认 dilations / 短 dilations [1,2] / 去逐帧监督（frame_weight=0）。
任一臂相对默认臂的改进主张只来自 bootstrap：CI 跨 0 → not_proven。
"""
from __future__ import annotations

import math
from dataclasses import replace

from drone_rescue.evaluation.bootstrap import paired_grouped_bootstrap
from drone_rescue.evaluation.metrics import binary_metrics, window_log_likelihood
from drone_rescue.training.train import TrainConfig, train_cv

DEFAULT_ARMS = {
    "default": {},
    "short_dilations": {"dilations": (1, 2)},
    "no_frame_supervision": {"frame_weight": 0.0},
}


def compare_oof(
    baseline_scores,
    candidate_scores,
    groups,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    *,
    labels,
) -> dict:
    """paired bootstrap：delta = candidate - baseline，正值表示候选更好。"""
    pairs = [
        (float(base), float(cand), group, label)
        for base, cand, group, label in zip(baseline_scores, candidate_scores, groups,
                                            labels, strict=True)
        if math.isfinite(float(base)) and math.isfinite(float(cand))
    ]
    if len(pairs) < 2:
        raise ValueError("not enough finite OOF pairs for comparison")
    base, cand, valid_groups, valid_labels = zip(*pairs)
    result = paired_grouped_bootstrap(
        window_log_likelihood(cand, valid_labels), window_log_likelihood(base, valid_labels),
        valid_groups,
        n_boot=n_boot, seed=seed, alpha=alpha,
    )
    result["comparison"] = "candidate - baseline"
    result["score"] = "window_log_likelihood"
    result["claim_allowed"] = result["verdict"] != "not_proven"
    result["n_pairs"] = len(pairs)
    return result


def run_ablations(
    payload: dict,
    base_cfg: TrainConfig,
    arms: dict | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    arms = DEFAULT_ARMS if arms is None else arms
    if "default" not in arms:
        raise ValueError("arms must include a 'default' arm as the baseline")
    results: dict[str, dict] = {}
    baseline_scores = None
    baseline_groups = None
    baseline_labels = None
    for name, overrides in arms.items():
        cfg = replace(base_cfg, **overrides)
        _state, report = train_cv(payload, cfg)
        scores = report["oof_probabilities"]
        valid = [(label, probability) for probability, label in
                 zip(scores, report["oof_labels"], strict=True) if math.isfinite(probability)]
        if {label for label, _ in valid} != {0, 1}:
            raise ValueError(f"arm {name!r} needs finite OOF predictions for both classes")
        labels, probabilities = zip(*valid)
        results[name] = {
            "dilations": list(cfg.dilations),
            "frame_weight": float(cfg.frame_weight),
            "valid_oof": len(valid),
            "scores": [score if math.isfinite(score) else None for score in scores],
            "metrics": binary_metrics(labels, probabilities),
        }
        if name == "default":
            baseline_scores = scores
            baseline_groups = report["oof_groups"]
            baseline_labels = report["oof_labels"]
    if baseline_scores is None or baseline_groups is None:
        raise RuntimeError("default arm did not produce OOF scores")
    for name, result in results.items():
        if name == "default":
            result["comparison"] = None
            continue
        result["comparison"] = compare_oof(
            baseline_scores, [float("nan") if score is None else score for score in result["scores"]],
            baseline_groups, n_boot=n_boot, seed=seed, alpha=alpha, labels=baseline_labels,
        )
    return {
        "arms": results,
        "protocol": {
            "comparison": "candidate - baseline",
            "n_boot": int(n_boot),
            "seed": int(seed),
            "alpha": float(alpha),
            "independent_holdout": False,
            "note": "OOF 来自各折单模型；部署权重为折参数平均，阈值/指标相对独立集偏乐观。",
        },
    }
