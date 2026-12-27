"""Pretrain a person detector on aerial video frames, then adapt it to water scenes."""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
from ultralytics import YOLO
import ultralytics
import yaml

ROOT = Path(__file__).resolve().parents[1]
JOINT = ROOT / "outputs/joint"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("pretrain", "finetune"))
    parser.add_argument("--name")
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data", type=Path, help="use a prepared one-class dataset specification")
    args = parser.parse_args()
    source = JOINT / "maritime_pretraining"
    probe = JOINT / "amp_probe_yolo26n.pt"
    ultralytics.YOLO = lambda name, *a, **kw: YOLO(str(probe) if name == "yolo26n.pt" else name, *a, **kw)
    pretrain = args.stage == "pretrain"
    run = args.name or f"maritime_person_{args.stage}_v1"
    parent = ROOT / "outputs/train"
    initial = args.initial or (probe if pretrain else parent / "maritime_person_pretrain_v1/weights/best.pt")
    config = args.data or (source / "data.yaml" if pretrain else prepare_finetuning(source))
    spec = yaml.safe_load(config.read_text())
    images = len(Path(spec["train"]).read_text().splitlines())
    print(args.stage, images, initial, flush=True)
    model = YOLO(str(initial))
    epochs = args.epochs if args.epochs is not None else (2 if pretrain else 3)
    model.train(data=str(config), device=0, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                epochs=epochs, optimizer="AdamW", lr0=.0008 if pretrain else .00065,
                warmup_epochs=0. if not pretrain else 1.,
                close_mosaic=int(epochs > 1), mosaic=.35, mixup=0, degrees=3, seed=42, deterministic=True,
                project=str(parent), name=run, exist_ok=False)
    (parent / run / "train_summary.json").write_text(json.dumps({"stage": args.stage, "training_images": images,
        "epochs": epochs, "imgsz": args.imgsz, "initial": str(initial), "dataset": str(config)}, indent=2),
        encoding="utf-8")


def prepare_finetuning(source):
    out = JOINT / "maritime_person_finetuning"
    images, labels = out / "images/train", out / "labels/train"
    for folder in (images, labels):
        folder.mkdir(parents=True, exist_ok=True)
    # Retain aerial data while adapting to small target, pool and oblique footage.
    # The pretraining stage has already used every aerial frame. Sample replay
    # across every video so adaptation has meaningful exposure to other views.
    aerial = (source / "train.txt").read_text().splitlines()[::5]
    extension = (JOINT / "yolo_swiftwater_wave8/train_sample.txt").read_text().splitlines()
    for index, name in enumerate(extension):
        path = Path(name)
        parts = list(path.parts)
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
        annotation = Path(*parts).with_suffix(".txt")
        dest = images / f"behavior_{index:05d}.jpg"
        if not dest.is_file():
            frame = cv2.imread(str(path))
            if frame is None or not cv2.imwrite(str(dest), frame):
                raise OSError(path)
        rows = [line.split() for line in annotation.read_text().splitlines() if line.strip()] if annotation.exists() else []
        (labels / f"{dest.stem}.txt").write_text("\n".join(" ".join(["0", *row[1:]]) for row in rows))
        aerial.append(dest.as_posix())
    manifest = out / "train.txt"
    manifest.write_text("\n".join(aerial) + "\n")
    cfg = yaml.safe_load((source / "data.yaml").read_text())
    cfg["train"] = manifest.as_posix()
    cfg_path = out / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg_path


if __name__ == "__main__":
    main()
