"""YOLO 训练/评估封装（Task 20 的代码入口；GPU 长任务本身是外部步骤）。"""
from __future__ import annotations

import json
from pathlib import Path


def _metric_dict(results) -> dict:
    metrics = {key: float(value) for key, value in results.results_dict.items()}
    names = results.names if isinstance(results.names, dict) else dict(enumerate(results.names))
    box = getattr(results, "box", None)
    per_class = {}
    if box is not None:
        class_indices = getattr(box, "ap_class_index", list(range(len(names))))
        maps = getattr(box, "maps", [])
        precision = getattr(box, "p", [])
        recall = getattr(box, "r", [])
        for position, class_id in enumerate(class_indices):
            entry = {"name": names.get(int(class_id), str(class_id))}
            if position < len(maps):
                entry["mAP50-95"] = float(maps[position])
            if position < len(precision):
                entry["precision"] = float(precision[position])
            if position < len(recall):
                entry["recall"] = float(recall[position])
            per_class[str(int(class_id))] = entry
        for key in ("mp", "mr", "map50", "map"):
            if hasattr(box, key):
                metrics[f"box_{key}"] = float(getattr(box, key))
    speed = getattr(results, "speed", {}) or {}
    return {
        "metrics": metrics,
        "per_class": per_class,
        "speed_ms": {key: float(value) for key, value in speed.items()},
    }


def evaluate_yolo(
    weights,
    data_yaml,
    split: str,
    output_dir,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    conf: float = 0.001,
    iou: float = 0.7,
    workers: int = 0,
) -> dict:
    from ultralytics import YOLO

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    results = model.val(
        data=str(data_yaml), split=split, imgsz=imgsz, batch=batch,
        device=device, conf=conf, iou=iou, workers=workers,
        project=str(output_dir.parent), name=output_dir.name,
        exist_ok=True, plots=True, verbose=True,
    )
    payload = _metric_dict(results)
    payload.update({
        "weights": str(weights), "data": str(data_yaml),
        "split": split, "imgsz": imgsz, "batch": batch,
        "confidence_threshold": conf, "nms_iou": iou,
    })
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def train_yolo(
    weights,
    data_yaml,
    hyp_yaml,
    project: Path,
    name: str,
    epochs: int = 90,
    imgsz: int = 640,
    batch: int = 12,
    device: str = "0",
    workers: int = 4,
    patience: int = 30,
    seed: int = 42,
    cache: bool = False,
    lr0: float | None = None,
    optimizer: str | None = None,
    warmup_epochs: float | None = None,
    weight_decay: float | None = None,
    label_smoothing: float = 0.0,
    freeze: int = 0,
    close_mosaic: int = 10,
    resume: bool = False,
):
    from ultralytics import YOLO

    if resume and not Path(weights).is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {weights}")
    model = YOLO(str(weights))
    train_args = {
        "data": str(data_yaml), "cfg": str(hyp_yaml), "epochs": epochs,
        "imgsz": imgsz, "batch": batch, "device": device, "workers": workers,
        "amp": True, "cache": cache, "cos_lr": True, "patience": patience,
        "close_mosaic": close_mosaic, "project": str(project), "name": name,
        "exist_ok": True, "seed": seed, "deterministic": True,
        "label_smoothing": label_smoothing, "freeze": freeze or None,
    }
    for key, value in (
        ("lr0", lr0), ("optimizer", optimizer),
        ("warmup_epochs", warmup_epochs), ("weight_decay", weight_decay),
    ):
        if value is not None:
            train_args[key] = value
    if resume:
        train_args["resume"] = True
    model.train(**train_args)
    trainer = getattr(model, "trainer", None)
    save_dir = Path(getattr(trainer, "save_dir", Path(project) / name)).resolve()
    summary = {
        "save_dir": str(save_dir),
        "weights": {
            "best": str(save_dir / "weights" / "best.pt"),
            "last": str(save_dir / "weights" / "last.pt"),
        },
        "data": str(data_yaml), "hyp": str(hyp_yaml), "epochs": epochs,
        "imgsz": imgsz, "batch": batch, "seed": seed, "resumed": resume,
    }
    (save_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return save_dir
