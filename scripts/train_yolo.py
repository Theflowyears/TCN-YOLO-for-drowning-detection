"""Task 20：YOLO 训练入口（GPU 长任务，本身需外部数据/权重）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.config import ProjectPaths  # noqa: E402
from drone_rescue.training.yolo import train_yolo  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 YOLO 溺水检测模型")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--weights", default=None)
    parser.add_argument("--resume", action="store_true", help="resume from the last.pt given in --weights")
    parser.add_argument("--data", default=None)
    parser.add_argument("--hyp", default=str(ROOT / "configs" / "yolo_hyp.yaml"))
    parser.add_argument("--name", default="yolo11s_clean")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--optimizer", default=None)
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--close-mosaic", type=int, default=10)
    args = parser.parse_args()
    if args.resume and not args.weights:
        parser.error("--resume requires --weights pointing to a saved training checkpoint")

    paths = ProjectPaths.from_root(args.root)
    weights = Path(args.weights) if args.weights else paths.weights / "pretrained" / "yolo11s.pt"
    data = Path(args.data) if args.data else paths.canonical / "data.yaml"
    save_dir = train_yolo(
        weights=weights, data_yaml=data, hyp_yaml=Path(args.hyp),
        project=paths.outputs / "train", name=args.name,
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, patience=args.patience,
        cache=args.cache, lr0=args.lr0, optimizer=args.optimizer,
        warmup_epochs=args.warmup_epochs, weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing, freeze=args.freeze,
        close_mosaic=args.close_mosaic, resume=args.resume,
    )
    print(f"训练完成: {save_dir}")


if __name__ == "__main__":
    main()
