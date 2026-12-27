"""Run joint YOLO–TCN alert inference or calibrate it on labeled videos."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.data.manifest import source_group_identity  # noqa: E402
from drone_rescue.evaluation.video_alerts import (  # noqa: E402
    AlertSettings, calibrate_and_test, replay_alerts,
)


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_events(events, frame_limit: int | None, *, allow_concurrent=False) -> None:
    if not isinstance(events, list):
        raise ValueError("events must be a list of frame intervals")
    previous_end = 0
    for event in events:
        if not isinstance(event, list) or len(event) != 2:
            raise ValueError("events must contain [start, end) frame pairs")
        start, end = event
        if type(start) is not int or type(end) is not int or not previous_end <= start < end:
            raise ValueError("events must have ordered, nonoverlapping integer frame bounds")
        if frame_limit is not None and end > frame_limit:
            raise ValueError("event frames must be relative to the source interval")
        previous_end = start if allow_concurrent else end


def read_manifest(path: Path, *, graded=False) -> list[dict]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("expected a nonempty JSON list of video entries")
    groups = {}
    intervals = defaultdict(list)
    file_digests = {}
    for entry in entries:
        split = entry["split"]
        group = entry["group"]
        if split not in {"val", "test"} or not isinstance(group, str) or not group.strip():
            raise ValueError("video entries require split=val or test and a nonempty source group")
        if groups.setdefault(source_group_identity(group.strip().casefold()), split) != split:
            raise ValueError(f"video source group {group!r} crosses the validation/test boundary")
        video = (path.parent / entry["video"]).resolve(strict=True)
        if video not in file_digests:
            file_digests[video] = file_sha256(video)
        digest = file_digests[video]
        start = entry.get("start_frame", 0)
        stop = entry.get("end_frame")
        if type(start) is not int or start < 0 or (
            stop is not None and (type(stop) is not int or stop <= start)
        ):
            raise ValueError(f"invalid source interval: {video}")
        span_end = float("inf") if stop is None else stop
        group_id = source_group_identity(group.strip().casefold())
        for earlier_group, earlier_start, earlier_end in intervals[digest]:
            overlapping = start < earlier_end and earlier_start < span_end
            if earlier_group != group_id or overlapping:
                raise ValueError(f"duplicate video content or conflicting source intervals: {video}")
        intervals[digest].append((group_id, start, span_end))
        if graded and entry['events'] and entry.get('event_targets') is None:
            raise ValueError('graded evaluation requires a target track for each event')
        validate_events(entry["events"], None if stop is None else stop - start,allow_concurrent=graded)
        targets = entry.get("event_targets")
        if targets is not None:
            if not isinstance(targets, list) or len(targets) != len(entry["events"]):
                raise ValueError("event_targets must provide one target track per event")
            for (begin, end), keyframes in zip(entry["events"], targets, strict=True):
                if not isinstance(keyframes, list) or not keyframes:
                    raise ValueError("each event target requires at least one keyframe")
                previous = begin - 1
                for keyframe in keyframes:
                    if not isinstance(keyframe, list) or len(keyframe) != 2:
                        raise ValueError("target keyframes must contain a frame and normalized box")
                    frame, box = keyframe
                    if type(frame) is not int or not previous < frame < end:
                        raise ValueError("target frames must be ordered inside the event")
                    if not isinstance(box, list) or len(box) != 4 or any(
                        type(value) not in (int, float) or not math.isfinite(value) for value in box
                    ):
                        raise ValueError("expected normalized target xyxy coordinates")
                    x1, y1, x2, y2 = box
                    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                        raise ValueError("expected normalized target xyxy coordinates")
                    previous = frame
        entry["video"] = video
        entry["video_sha256"] = digest
    for split in ("val", "test"):
        labels = {bool(entry["events"]) for entry in entries if entry["split"] == split}
        if labels != {False, True}:
            raise ValueError(f"{split} requires positive and negative videos")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--manifest", type=Path, help="JSON list with video, group, split and events")
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--temporal", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cooperative", action="store_true",
                        help="use track reliability and both motion heads at 10 Hz (person YOLO only)")
    parser.add_argument("--aerial-temporal", type=Path, help="optional second small-target TCN")
    parser.add_argument("--review-weights", type=Path, help="secondary YOLO person verifier")
    parser.add_argument("--pose-weights", type=Path, help="YOLO11 pose ONNX for repeated arm signals")
    parser.add_argument("--require-head", action="store_true", help="require face keypoints for pose boost")
    parser.add_argument("--approach-gate", action="store_true", help="experimental discount for directed approaches")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--stride", type=int, default=1)
    sampling.add_argument("--sample-hz", type=float,
                          help="sample at a fixed rate and normalize motion to a 30 fps reference")
    parser.add_argument("--max-age", type=int, help="maximum missed source frames per track")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--tiled", action="store_true", help="also detect in four overlapping image crops")
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--tracking-confidence", type=float,
                        help="allow lower-confidence boxes to update established tracks")
    parser.add_argument("--fusion-weight", type=float, default=0.6)
    parser.add_argument("--frame-score-weight", type=float, default=0.0,
                        help="blend the TCN's latest-frame logits with its window logits")
    parser.add_argument("--detector-temperature", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, help="override the default threshold for one video")
    parser.add_argument("--tile-grid", type=int, choices=(2, 3), default=2,
                        help="number of tile rows and columns, used with --tiled")
    parser.add_argument("--include-boxes", action="store_true",
                        help="include the observed box for each scored track in the output")
    parser.add_argument("--max-per-minute", type=float, default=1.0)
    parser.add_argument("--min-credit", type=float, default=5)
    parser.add_argument("--cooldown", type=float, default=8)
    args = parser.parse_args()
    if args.cooperative:
        if args.stride != 1 or args.sample_hz not in (None, 10) or args.frame_score_weight:
            parser.error("cooperative mode requires 10 Hz and automatic head weighting")
        args.sample_hz = 10
    if args.manifest and args.threshold is not None:
        parser.error("evaluation selects threshold on validation videos")
    if not 0 < args.fusion_weight < 1:
        parser.error("joint inference requires 0 < fusion-weight < 1")
    if args.imgsz < 1:
        parser.error("imgsz must be positive")
    if args.tile_grid != 2 and not args.tiled:
        parser.error("--tile-grid 3 requires --tiled")

    entries = read_manifest(args.manifest) if args.manifest else []
    from drone_rescue.inference.joint import JointScorer

    scorer = JointScorer(args.detector, args.temporal, device=args.device,
                         confidence=args.confidence, fusion_weight=args.fusion_weight, cooperative=args.cooperative,
                         aerial_weights=args.aerial_temporal, approach_gate=args.approach_gate,
                         review_weights=args.review_weights, pose_weights=args.pose_weights, require_head=args.require_head,
                         detector_temperature=args.detector_temperature,
                         frame_score_weight=args.frame_score_weight, imgsz=args.imgsz,
                         tiled=args.tiled, tile_grid=args.tile_grid, tracking_confidence=args.tracking_confidence)
    if entries and not scorer.training_groups:
        raise ValueError("video acceptance requires a TCN checkpoint with training source groups")
    training_groups = {source_group_identity(group.strip().casefold()) for group in scorer.training_groups}
    if training_groups & {source_group_identity(entry["group"].strip().casefold()) for entry in entries}:
        raise ValueError("the TCN trained on a source group from the evaluation manifest")
    settings = AlertSettings(min_credit=args.min_credit, cooldown=args.cooldown)
    report = {
        "detector": {"path": str(args.detector.resolve()), "sha256": file_sha256(args.detector)},
        "temporal": {"path": str(args.temporal.resolve()), "sha256": file_sha256(args.temporal)},
        "stride": args.stride, "sample_hz": args.sample_hz, "imgsz": args.imgsz,
        "tiled": args.tiled, "tile_grid": args.tile_grid if args.tiled else None, "confidence": args.confidence,
        "tracking_confidence": args.tracking_confidence,
        "cooperative": args.cooperative,
        "approach_gate": args.approach_gate,
        "require_head": args.require_head,
        "aerial_temporal": ({"path": str(args.aerial_temporal.resolve()),
                             "sha256": file_sha256(args.aerial_temporal)} if args.aerial_temporal else None),
        "fusion_weight": None if args.cooperative else args.fusion_weight,
        "frame_score_weight": None if args.cooperative else args.frame_score_weight,
        "detector_temperature": args.detector_temperature,
        "detector_class_aware": scorer.class_aware,
        "min_observed_frames": scorer.min_length,
        "min_credit": settings.min_credit, "cooldown": settings.cooldown,
    }
    for name in ("review_weights", "pose_weights"):
        path = getattr(args, name)
        if path:
            report[name] = {"path": str(path.resolve()), "sha256": file_sha256(path)}
    if args.video:
        trace = scorer.score_video(args.video, stride=args.stride, batch_size=args.batch_size,
                                   max_age=args.max_age, sample_hz=args.sample_hz,
                                   include_boxes=args.include_boxes)
        if args.threshold is not None:
            settings = replace(settings, threshold=args.threshold)
        report.update({"video": str(args.video.resolve()), "threshold": settings.threshold,
                       **trace, "alerts": replay_alerts(trace, settings)})
    else:
        by_split = {"val": [], "test": []}
        for entry in entries:
            trace = scorer.score_video(entry["video"], stride=args.stride, batch_size=args.batch_size,
                                       max_age=args.max_age, start_frame=entry.get("start_frame", 0),
                                       end_frame=entry.get("end_frame"), sample_hz=args.sample_hz,
                                       include_boxes=args.include_boxes or "event_targets" in entry)
            trace.update({**entry, "video": str(entry["video"])})
            by_split[entry["split"]].append(trace)
            print(f"{entry['split']} {entry['group']}: {trace['frame_count']} frames, "
                  f"{len(trace['scores'])} joint scores", flush=True)
        report.update(calibrate_and_test(by_split["val"], by_split["test"],
                                         thresholds=[i / 100 for i in range(41, 100)],
                                         max_per_minute=args.max_per_minute, settings=settings))
        report["manifest_sha256"] = file_sha256(args.manifest)
        report["video_traces"] = by_split
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                        encoding="utf-8")
    print(args.out.resolve())
    if args.manifest and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
