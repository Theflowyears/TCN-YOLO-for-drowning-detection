"""Task 23：三组消融 + 配对比较（GPU 长任务失败不阻塞时序层交付）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.config import ProjectPaths  # noqa: E402
from drone_rescue.evaluation.ablations import run_ablations  # noqa: E402
from drone_rescue.training.train import TrainConfig, load_feature_payload  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="三组消融 + 配对 bootstrap")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--features", default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    paths = ProjectPaths.from_root(args.root)
    feature_path = Path(args.features) if args.features else paths.tcn_data / "features.pt"
    payload = load_feature_payload(feature_path)
    cfg = TrainConfig(
        folds=args.folds, epochs=args.epochs, seed=args.seed,
        device=args.device, hidden_dim=args.hidden_dim,
    )
    report = run_ablations(payload, cfg, n_boot=args.n_boot, seed=args.seed)
    out = Path(args.out) if args.out else paths.outputs / "ablations.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    summary = {
        name: {
            "verdict": (arm["comparison"] or {}).get("verdict", "baseline"),
            "ci": [
                (arm["comparison"] or {}).get("ci_low"),
                (arm["comparison"] or {}).get("ci_high"),
            ],
            "valid_oof": arm["valid_oof"],
            "balanced_accuracy": arm["metrics"]["balanced_accuracy"],
            "recall": arm["metrics"]["recall"],
            "specificity": arm["metrics"]["specificity"],
        }
        for name, arm in report["arms"].items()
    }
    print(json.dumps({"arms": summary, "protocol": report["protocol"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
