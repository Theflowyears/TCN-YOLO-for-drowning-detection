"""Compare labeled boxes with matched YOLO boxes on the same annotated frames."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.data.build import build_payload_from_frames  # noqa: E402
from drone_rescue.data.manifest import load_annotated_frames  # noqa: E402
from drone_rescue.data.seadronessee import load_seadronessee_frames, require_license_record  # noqa: E402
from drone_rescue.inference.joint import predict_detections  # noqa: E402
from drone_rescue.tracking.geometry import Detection, iou  # noqa: E402


def match_box_indices(labels, predictions, min_iou: float) -> list[tuple[int, int]]:
    """Match annotated and predicted boxes by overlap, without a class lock."""
    if not labels or not predictions:
        return []
    overlaps = np.asarray([[iou(label, pred) for pred in predictions] for label in labels])
    valid = overlaps >= min_iou
    # A valid match outweighs the sum of all possible IoU tie-breakers.
    weights = np.where(valid, min(overlaps.shape) + 1 + overlaps, 0)
    label_indices, prediction_indices = linear_sum_assignment(weights, maximize=True)
    return [(i, j) for i, j in zip(label_indices, prediction_indices, strict=True) if valid[i, j]]


def match_labeled_boxes(labels, predictions, min_iou: float) -> list[Detection]:
    indices = match_box_indices([label.bbox for label in labels], [pred.bbox for pred in predictions], min_iou)
    return [Detection(labels[i].class_id, predictions[j].bbox, predictions[j].confidence) for i, j in indices]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--seadronessee-root", type=Path)
    parser.add_argument("--shards", nargs="+", default=["shard_000"])
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], nargs="+", default=["train", "val"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--appearance", choices=["mobilenet", "none"], default="mobilenet")
    args = parser.parse_args()
    if not 0 < args.iou <= 1 or not 0 <= args.confidence <= 1 or args.batch_size < 1:
        parser.error("expected 0 < iou <= 1, confidence in [0, 1], and positive batch-size")

    if args.manifest:
        frames = [frame for frame in load_annotated_frames(args.manifest) if frame.split in args.split]
        source_report = {"manifest": str(args.manifest.resolve())}
    else:
        license_record = require_license_record(ROOT / "data/manifests/source_licenses.jsonl", "SeaDronesSee")
        frames = [frame for shard in args.shards
                  for frame in load_seadronessee_frames(args.seadronessee_root, shard=shard)]
        source_report = {"seadronessee": str(args.seadronessee_root.resolve()),
                         "shards": args.shards, "license": license_record}
    if not frames:
        raise ValueError("no annotated frames in selected splits")
    detector = YOLO(str(args.detector))
    predicted_frames = []
    by_split = {}
    for start in range(0, len(frames), args.batch_size):
        batch = frames[start:start + args.batch_size]
        images = []
        for frame in batch:
            image = cv2.imread(str(frame.image_path))
            if image is None:
                raise ValueError(f"cannot decode manifest frame: {frame.image_path}")
            images.append(image)
        predictions = predict_detections(detector, images, confidence=args.confidence,
                                         imgsz=args.imgsz, device=args.device)
        for frame, boxes in zip(batch, predictions, strict=True):
            matched = match_labeled_boxes(frame.detections, boxes, args.iou)
            counters = by_split.setdefault(frame.split, {"annotated": Counter(), "matched": Counter(),
                                                         "frames": 0, "unmatched_predictions": 0})
            counters["frames"] += 1
            counters["annotated"].update(det.class_id for det in frame.detections)
            counters["matched"].update(det.class_id for det in matched)
            counters["unmatched_predictions"] += len(boxes) - len(matched)
            predicted_frames.append(replace(frame, detections=matched))
        if start % (args.batch_size * 25) == 0:
            print(f"predicted {min(start + args.batch_size, len(frames))}/{len(frames)} frames", flush=True)

    args.out.mkdir(parents=True, exist_ok=False)
    appearance = args.appearance if args.appearance == "mobilenet" else None
    report = {**source_report, "detector_weights": str(args.detector.resolve()),
              "iou": args.iou, "confidence": args.confidence, "by_split": by_split}
    for name, observations in (("annotated", frames), ("detector", predicted_frames)):
        try:
            payload, windows, summary = build_payload_from_frames(observations, appearance=appearance)
        except ValueError as exc:
            if str(exc) != "no temporal windows were built":
                raise
            report[name] = {"windows": 0}
        else:
            torch.save(payload, args.out / f"{name}.pt")
            (args.out / f"{name}_windows.json").write_text(
                json.dumps([window.to_manifest() for window in windows], ensure_ascii=False), encoding="utf-8")
            report[name] = summary
    (args.out / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
