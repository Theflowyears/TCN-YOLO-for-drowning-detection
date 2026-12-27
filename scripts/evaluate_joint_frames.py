"""Diagnose joint localization and state recognition on annotated sparse frames."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.data.manifest import load_annotated_frames, source_group_identity  # noqa: E402
from drone_rescue.inference.joint import JointScorer  # noqa: E402
from drone_rescue.pipeline import DROWNING_CLASS  # noqa: E402
from scripts.build_detector_tcn_data import match_box_indices  # noqa: E402


def grade_rows(rows, threshold: float, *, require_both_classes: bool = True) -> dict:
    total = [0, 0]
    localized = [0, 0]
    scored = [0, 0]
    correct = [0, 0]
    for label, seen, risk in rows:
        total[label] += 1
        localized[label] += seen
        if risk is not None:
            scored[label] += 1
            correct[label] += (risk >= threshold) == bool(label)
    if not sum(total) or (require_both_classes and not all(total)):
        raise ValueError("both ground-truth classes are required")
    rates = [hit / count if count else None for hit, count in zip(correct, total, strict=True)]
    return {"accuracy": sum(correct) / sum(total),
            "balanced_accuracy": sum(rates) / 2 if all(total) else None,
            "positive_recall": rates[1], "correct": correct, "localized": localized,
            "scored": scored, "annotated": total,
            "missed_localization": [count - hit for count, hit in zip(total, localized, strict=True)],
            "missing_temporal_score": [hit - evidence for hit, evidence in zip(localized, scored, strict=True)],
            "incorrect_state": [evidence - hit for evidence, hit in zip(scored, correct, strict=True)],
            "localization_coverage": sum(localized) / sum(total),
            "temporal_coverage": sum(scored) / sum(total),
            "accuracy_on_scored": sum(correct) / sum(scored) if any(scored) else None}


def score_annotations(frames, scorer: JointScorer, batch_size: int, max_age: int = 8,
                      *, group_results: dict | None = None) -> tuple[list, dict]:
    grouped = defaultdict(list)
    for frame in frames:
        grouped[frame.source_group].append(frame)

    rows = []
    extra = 0
    for group, observations in sorted(grouped.items()):
        group_start = len(rows)
        observations.sort(key=lambda frame: frame.frame_index)
        if len({frame.frame_index for frame in observations}) != len(observations):
            raise ValueError(f"duplicate annotation frame index in source group {group!r}")

        def images():
            for frame in observations:
                image = cv2.imread(str(frame.image_path))
                if image is None:
                    raise ValueError(f"cannot decode annotated frame: {frame.image_path}")
                yield frame.frame_index, image

        results = scorer.score_images(images(), max_age=max_age, batch_size=batch_size)
        for frame, (index, predicted, risks) in zip(observations, results, strict=True):
            if index != frame.frame_index:
                raise RuntimeError("model score does not align with its annotation frame")
            risk_by_track = {track: risk for _, track, risk in risks}
            track_ids = list(predicted)
            matches = dict(match_box_indices([gt.bbox for gt in frame.detections],
                                             list(predicted.values()), 0.5))
            extra += len(predicted) - len(matches)
            for i, gt in enumerate(frame.detections):
                j = matches.get(i)
                risk = risk_by_track.get(track_ids[j]) if j is not None else None
                rows.append((int(gt.class_id == DROWNING_CLASS), j is not None, risk))
        if group_results is not None:
            group_results[group] = {"frames": len(observations), "rows": rows[group_start:]}
    return rows, {"frames": len(frames), "groups": len(grouped), "unmatched_predictions": extra}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--temporal", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tiled", action="store_true", help="also detect in four overlapping image crops")
    parser.add_argument("--max-age", type=int, default=8)
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--fusion-weight", type=float, default=0.6)
    parser.add_argument("--frame-score-weight", type=float, default=0.0)
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.max_age, args.imgsz) < 1 or not 0 < args.fusion_weight < 1:
        parser.error("expected positive batch-size, max-age and imgsz, and 0 < fusion-weight < 1")
    with args.manifest.open("rb") as handle:
        manifest_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    frames = load_annotated_frames(args.manifest)
    scorer = JointScorer(args.detector, args.temporal, device=args.device,
                         confidence=args.confidence, fusion_weight=args.fusion_weight,
                         frame_score_weight=args.frame_score_weight, imgsz=args.imgsz, tiled=args.tiled)
    training_groups = {source_group_identity(group) for group in scorer.training_groups}
    if args.evaluate_test and not training_groups:
        raise ValueError("test evaluation requires a TCN checkpoint with training source groups")
    report = {"protocol": "sparse_annotated_frames", "manifest": str(args.manifest.resolve()),
              "manifest_sha256": manifest_hash,
              "detector": str(args.detector.resolve()),
              "temporal": str(args.temporal.resolve()), "iou": 0.5,
              "confidence": args.confidence, "fusion_weight": args.fusion_weight,
              "frame_score_weight": args.frame_score_weight, "imgsz": args.imgsz, "tiled": args.tiled,
              "detector_class_aware": scorer.class_aware, "max_age_frames": args.max_age,
              "min_observed_frames": scorer.min_length}
    threshold = None
    for split in (["val", "test"] if args.evaluate_test else ["val"]):
        selected = [frame for frame in frames if frame.split == split]
        if training_groups & {source_group_identity(frame.source_group) for frame in selected}:
            raise ValueError(f"TCN training groups overlap {split} annotation groups")
        group_results = {}
        rows, counts = score_annotations(selected, scorer, args.batch_size, args.max_age,
                                         group_results=group_results)
        if threshold is None:
            candidates = [(k / 100, grade_rows(rows, k / 100)) for k in range(1, 100)]
            threshold, metrics = max(candidates, key=lambda item: (
                item[1]["balanced_accuracy"], item[1]["accuracy"], item[0],
            ))
        else:
            metrics = grade_rows(rows, threshold)
        report[split] = {**counts, **metrics}
        print(f"{split}: {report[split]}", flush=True)
        report[split]["source_groups"] = {
            group: {"frames": detail["frames"],
                    **grade_rows(detail["rows"], threshold, require_both_classes=False)}
            for group, detail in group_results.items()
        }
    report["threshold"] = threshold
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
