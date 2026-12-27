"""Task 16：新旧模型配对比较脚本。

分数记录格式（JSON list）：
``[{"group": "video:a", "baseline": 0.51, "candidate": 0.56}, ...]``
改进主张只来自 evaluation.bootstrap（CI 跨 0 → not_proven）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.evaluation.compare import (  # noqa: E402
    compare_models,
    validate_checkpoint_metadata,
)


def _load_checkpoint(path: Path) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="配对分组 bootstrap 比较两个模型")
    parser.add_argument("--records", required=True, help="逐 clip 分数 JSON list")
    parser.add_argument("--baseline-checkpoint", default=None)
    parser.add_argument("--candidate-checkpoint", default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    for path in (args.baseline_checkpoint, args.candidate_checkpoint):
        if path:
            validate_checkpoint_metadata(_load_checkpoint(Path(path)))
    records = json.loads(Path(args.records).read_text(encoding="utf-8"))
    result = compare_models(
        records, n_boot=args.n_boot, seed=args.seed, alpha=args.alpha
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
