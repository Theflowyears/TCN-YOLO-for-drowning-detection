"""训练 TCN checkpoint 并记录窗口级 OOF 诊断。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.config import ProjectPaths  # noqa: E402
from drone_rescue.training.train import train_tcn  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="K 折训练 TCN（部署权重=折参数平均）")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--features", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dilations", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--frame-weight", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--short-track-min", type=int,
                        help="train on shorter observed prefixes and record this minimum for inference")
    parser.add_argument("--max-per-minute", type=float, default=1.0,
                        help="记录供连续视频校准使用的每分钟误报预算")
    args = parser.parse_args()

    paths = ProjectPaths.from_root(args.root)
    features = Path(args.features) if args.features else paths.tcn_data / "features.pt"
    weights = Path(args.weights) if args.weights else paths.weights / "tcn" / "tcn_drowning.pth"
    metrics = Path(args.metrics) if args.metrics else paths.outputs / "tcn_metrics.json"
    report = train_tcn(
        features, weights, metrics,
        epochs=args.epochs, folds=args.folds, seed=args.seed,
        device=args.device, dilations=tuple(args.dilations),
        frame_weight=args.frame_weight, label_smoothing=args.label_smoothing,
        max_per_minute=args.max_per_minute,
        short_track_min=args.short_track_min,
    )
    summary = {
        "weights": str(weights),
        "metrics": str(metrics),
        "folds_trained": report["folds_trained"],
        "pooled_oof": report["pooled_oof"],
        "temperature": report["temperature"],
        "calibrated_threshold": report["calibrated_threshold"],
        "oof_candidate": report["oof_candidate"],
        "use_tcn": report["use_tcn"],
        "notes": report["notes"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
