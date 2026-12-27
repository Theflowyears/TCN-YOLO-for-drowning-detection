"""Task 23：消融编排与配对判定。"""
from __future__ import annotations

import torch

from drone_rescue.evaluation.ablations import compare_oof, run_ablations
from drone_rescue.training.train import TrainConfig


def _payload():
    torch.manual_seed(0)
    n, window, dim = 12, 5, 6
    lengths = torch.tensor([4, 4, 3, 5] * 3)
    rows, frame_y, mask, labels = [], [], [], []
    for index, length in enumerate(lengths.tolist()):
        rows.append(torch.randn(length, dim))
        label = index % 2
        labels.append(label)
        fy = torch.zeros(length, dtype=torch.long)
        if label:
            fy[0] = 1
        frame_y.append(fy)
        row_mask = torch.zeros(window, dtype=torch.bool)
        row_mask[:length] = True
        mask.append(row_mask)
    return {
        "features": torch.cat(rows),
        "mask": torch.stack(mask),
        "frame_y": torch.cat(frame_y),
        "lengths": lengths,
        "labels": torch.tensor(labels),
        "track_ids": [f"g{i // 2}" for i in range(n)],
    }


def test_compare_oof_identical_is_not_proven():
    scores = [0.2, 0.8, 0.5, 0.6, 0.4, 0.7]
    groups = ["v1", "v1", "v2", "v2", "v3", "v3"]
    result = compare_oof(scores, scores, groups, n_boot=200, seed=1, labels=[0, 1] * 3)
    assert result["verdict"] == "not_proven"
    assert result["claim_allowed"] is False


def test_compare_oof_filters_nan_pairs():
    baseline = [0.2, float("nan"), 0.5, 0.6]
    candidate = [0.4, 0.9, float("nan"), 0.8]
    groups = ["v1", "v1", "v2", "v2"]
    result = compare_oof(baseline, candidate, groups, n_boot=100, seed=1, labels=[0, 1] * 2)
    assert result["n_pairs"] == 2


def test_compare_oof_uses_the_true_class():
    result = compare_oof([0.1, 0.9] * 3, [0.9, 0.95] * 3, ["a", "a", "b", "b", "c", "c"],
                         n_boot=50, labels=[0, 1] * 3)
    assert result["verdict"] == "regression"


def test_run_ablations_structure_and_verdicts():
    cfg = TrainConfig(
        folds=3, epochs=1, seed=7, device="cpu", batch_size=8,
        hidden_dim=8, dilations=(1, 2), patience=2,
    )
    report = run_ablations(_payload(), cfg, n_boot=100, seed=7)
    assert set(report["arms"]) == {
        "default", "short_dilations", "no_frame_supervision"
    }
    assert report["arms"]["default"]["comparison"] is None
    for name in ("short_dilations", "no_frame_supervision"):
        comparison = report["arms"][name]["comparison"]
        assert comparison["verdict"] in {"improvement", "regression", "not_proven"}
        assert comparison["comparison"] == "candidate - baseline"
    assert report["protocol"]["independent_holdout"] is False
