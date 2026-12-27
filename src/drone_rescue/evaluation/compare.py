"""新旧模型配对比较（Task 16）：bootstrap 是唯一允许的「改进」主张来源。"""
from __future__ import annotations

from drone_rescue.evaluation.bootstrap import paired_grouped_bootstrap


def validate_checkpoint_metadata(checkpoint: dict) -> dict:
    """旧结构 checkpoint（BN/单头/无 mask/无 dilations）必须报清晰错误。"""
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a mapping")
    if "dilations" not in checkpoint:
        raise ValueError(
            "checkpoint lacks 'dilations': this is a pre-rewrite (BN/单头/无 mask) "
            "checkpoint and cannot be scored by the masked dual-head model"
        )
    if "state_dict" not in checkpoint:
        raise ValueError("checkpoint lacks 'state_dict'")
    return checkpoint


def paired_records_to_arrays(records, baseline_key: str = "baseline",
                             candidate_key: str = "candidate"):
    scores_a, scores_b, groups = [], [], []
    for record in records:
        groups.append(record["group"])
        scores_a.append(float(record[baseline_key]))
        scores_b.append(float(record[candidate_key]))
    return scores_a, scores_b, groups


def compare_models(records, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> dict:
    """比较 candidate 相对 baseline：delta = candidate - baseline，正值为改进。

    判定只来自 bootstrap：CI 跨 0 → not_proven，``claim_allowed=False``。
    """
    baseline, candidate, groups = paired_records_to_arrays(records)
    result = paired_grouped_bootstrap(
        candidate, baseline, groups, n_boot=n_boot, seed=seed, alpha=alpha
    )
    result["claim_allowed"] = result["verdict"] != "not_proven"
    result["comparison"] = "candidate - baseline"
    return result
