# scripts/score_test_groups.py
"""两份 checkpoint 在 DST1005 test 行上逐组配对打分，产 compare_models 的 records。

分数取平均对数似然（越高越好）：它不依赖阈值，避免把 threshold 这一自由参数混进
改进主张。混淆矩阵与 balanced-acc 另存 metrics，不参与 bootstrap。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.training.train import (  # noqa: E402
    TrainConfig, load_feature_payload, predict_probabilities,
)
from drone_rescue.evaluation.metrics import window_log_likelihood  # noqa: E402


def mean_log_likelihood(probs, labels, eps: float = 1e-6,
                        group: str | None = None) -> float:
    """平均对数似然（越高越好）。坏值当场报错，绝不让 NaN/inf 进 records.json。

    json.dumps 默认 allow_nan=True，会写出裸 NaN：Python 能读、RFC-8259 不合法，
    而且会静默污染 paired bootstrap，所以这里必须在写盘前失败。
    """
    return float(window_log_likelihood(probs, labels, eps=eps, group=group).mean())


def test_indices(payload) -> list[int]:
    return [i for i, split in enumerate(payload["splits"]) if split == "test"]


def group_records(payload, probs_a, probs_b, indices):
    labels = []
    for index in indices:
        raw = float(payload["labels"][index])
        if raw not in (0.0, 1.0):
            raise ValueError(
                f"row {index} (group {payload['groups'][index]!r}) has label "
                f"{raw}; expected 0 or 1"
            )
        labels.append(int(raw))
    if len(labels) != len(probs_a) or len(labels) != len(probs_b):
        raise ValueError(
            f"row count mismatch: labels {len(labels)} vs baseline {len(probs_a)} "
            f"vs candidate {len(probs_b)}"
        )
    by_group: dict[str, list[int]] = {}
    for position, index in enumerate(indices):
        by_group.setdefault(payload["groups"][index], []).append(position)
    records = []
    for group, positions in sorted(by_group.items()):
        group_labels = [labels[position] for position in positions]
        records.append({
            "group": group,
            "baseline": mean_log_likelihood(
                [probs_a[position] for position in positions], group_labels,
                group=group),
            "candidate": mean_log_likelihood(
                [probs_b[position] for position in positions], group_labels,
                group=group),
            "windows": len(positions),
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="test 行逐组配对打分")
    parser.add_argument("--payload", required=True, help="含 test 行的 features.pt")
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=str(ROOT / "outputs" / "records.json"))
    args = parser.parse_args()

    import torch

    payload = load_feature_payload(Path(args.payload))
    indices = test_indices(payload)
    if not indices:
        raise SystemExit("payload has no test rows; scoring would be meaningless")

    states, cfgs = [], []
    for path in (args.baseline_checkpoint, args.candidate_checkpoint):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "dilations" not in checkpoint:
            raise SystemExit(f"{path} lacks 'dilations' (pre-rewrite checkpoint)")
        cfgs.append(TrainConfig(
            device=args.device,
            hidden_dim=int(checkpoint.get("hidden_dim", 128)),
            kernel_size=int(checkpoint.get("kernel_size", 3)),
            dilations=tuple(checkpoint["dilations"]),
        ))
        states.append(checkpoint["state_dict"])

    scores = [
        predict_probabilities(payload, state, cfg, indices=indices)
        for state, cfg in zip(states, cfgs, strict=True)
    ]
    records = group_records(payload, scores[0], scores[1], indices)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2,
                              allow_nan=False), encoding="utf-8")
    print(json.dumps({"records": len(records), "test_rows": len(indices),
                      "groups": sorted({item["group"] for item in records})},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
