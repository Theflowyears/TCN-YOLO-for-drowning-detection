"""Measure and calibrate the full alert state machine on timed video evidence."""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean

from drone_rescue.alerts import AlertStateMachine
from drone_rescue.data.manifest import source_group_identity
from drone_rescue.tracking.geometry import iou


@dataclass(frozen=True)
class AlertSettings:
    threshold: float = 0.65
    min_credit: float = 5.0
    min_length: int = 1  # The TCN has already enforced its window's minimum length.
    cooldown: float = 8.0
    decay: float = 0.5
    reset_below: float = 0.4


def replay_alerts(trace: dict, settings: AlertSettings) -> list[dict]:
    fps = float(trace["fps"])
    frame_count = trace["frame_count"]
    if not math.isfinite(fps) or fps <= 0 or not isinstance(frame_count, int) or frame_count < 1:
        raise ValueError("trace requires positive fps and decoded frame_count")
    if not settings.reset_below < settings.threshold <= 1:
        raise ValueError("alert threshold must be above reset_below and at most 1")
    machine = AlertStateMachine(settings.threshold, settings.min_credit, settings.decay,
                                settings.cooldown, settings.min_length, settings.reset_below, fps)
    alerts = []
    previous_frame = -1
    seen_tracks = set()
    for frame, track, score in trace["scores"]:
        if not isinstance(frame, int) or not 0 <= frame < frame_count or frame < previous_frame:
            raise ValueError("scores must be ordered by valid integer frame indices")
        if frame != previous_frame:
            seen_tracks.clear()
            previous_frame = frame
        if track in seen_tracks or not 0 <= score <= 1:
            raise ValueError("expected one finite probability per track and frame")
        seen_tracks.add(track)
        if machine.update(track, score, frame):
            alerts.append({"frame_index": frame, "time_seconds": frame / fps,
                           "track_id": track, "risk": score})
    return alerts


def flag_overlapping_alerts(trace, alerts, cooldown):
    """Mark possible duplicate notifications for review, never discard raw alerts."""
    frames = {}
    for t, key, box in trace.get("boxes", ()):
        frames.setdefault(key, {})[t] = box
    records = []
    for i, alert in enumerate(alerts):
        current = frames.get(alert["track_id"], {})
        duplicate = None
        for j in reversed(range(i)):
            old = alerts[j]
            if alert["frame_index"] - old["frame_index"] >= cooldown * trace["fps"]:
                break
            if old["track_id"] == alert["track_id"]:
                continue
            previous = frames.get(old["track_id"], {})
            overlap = [t for t in current.keys() & previous.keys()
                       if old["frame_index"] <= t <= alert["frame_index"]
                       and iou(current[t], previous[t]) >= .35]
            if len(overlap) >= 2 and alert["frame_index"] - max(overlap) <= trace["fps"]:
                duplicate = j
                break
        records.append(dict(alert, possible_duplicate_of=duplicate))
    return records


def evaluate_videos(traces: list[dict], settings: AlertSettings) -> dict:
    """Events use non-overlapping frame intervals with an exclusive end frame."""
    tp = fp = tn = fn = total_events = false_alerts = 0
    wrong_target = missed_boxes = 0
    background_seconds = 0.0
    delays = []
    for trace in traces:
        alerts = replay_alerts(trace, settings)
        events = trace["events"]
        targets = trace.get("event_targets")
        if targets is not None and ("boxes" not in trace or len(targets) != len(events)):
            raise ValueError("target-aware scoring requires boxes and one target track per event")
        observations = {(frame, track): box for frame, track, box in trace.get("boxes", ())}
        matched_alerts = set()
        end = event_frames = 0
        for event_index, (start, stop) in enumerate(events):
            if not isinstance(start, int) or not isinstance(stop, int) or not (
                end <= start < stop <= trace["frame_count"]
            ):
                raise ValueError(f"invalid event intervals for {trace['group']!r}")
            end = stop
            event_frames += stop - start
            hits = []
            for alert_index, alert in enumerate(alerts):
                frame = alert["frame_index"]
                if not start <= frame < stop:
                    continue
                if targets is not None:
                    box = observations.get((frame, alert["track_id"]))
                    if box is None:
                        missed_boxes += 1
                        continue
                    if iou(box, interpolate_box(targets[event_index], frame)) < 0.3:
                        wrong_target += 1
                        continue
                hits.append(frame)
                matched_alerts.add(alert_index)
            if hits:
                delays.append((hits[0] - start) / trace["fps"])

        total_events += len(events)
        background_seconds += (trace["frame_count"] - event_frames) / trace["fps"]
        false_alerts += len(alerts) - len(matched_alerts)
        if events:
            tp += int(bool(matched_alerts))
            fn += int(not matched_alerts)
        else:
            fp += int(bool(alerts))
            tn += int(not alerts)

    if not tp + fn or not fp + tn or not background_seconds:
        raise ValueError("evaluation requires positive and negative videos with known timing")
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "video_accuracy": (tp + tn) / (tp + tn + fp + fn),
        "video_balanced_accuracy": (recall + specificity) / 2,
        "video_recall": recall, "video_specificity": specificity,
        "event_recall": len(delays) / total_events,
        "mean_alert_delay_seconds": mean(delays) if delays else None,
        "false_alerts_per_minute": false_alerts * 60 / background_seconds,
        "false_alerts": false_alerts, "background_seconds": background_seconds,
        "wrong_target_alerts": wrong_target, "missing_box_alerts": missed_boxes,
        "outside_event_alerts": false_alerts - wrong_target - missed_boxes,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "videos": len(traces), "groups": len({trace["group"] for trace in traces}),
    }


def interpolate_box(keyframes, frame):
    """Interpolate the annotated box between two reviewed source frames."""
    if frame <= keyframes[0][0]:
        return keyframes[0][1]
    for (start, first), (end, last) in zip(keyframes, keyframes[1:]):
        if frame <= end:
            weight = (frame - start) / (end - start)
            return tuple(a + weight * (b - a) for a, b in zip(first, last, strict=True))
    return keyframes[-1][1]


def calibrate_and_test(validation: list[dict], test: list[dict], *, thresholds,
                       max_per_minute: float, settings: AlertSettings = AlertSettings()) -> dict:
    """Choose a threshold on validation videos, then run one untouched test evaluation."""
    from dataclasses import replace

    if not math.isfinite(max_per_minute) or max_per_minute <= 0:
        raise ValueError("max_per_minute must be positive and finite")
    validation_groups = {source_group_identity(trace["group"]) for trace in validation}
    test_groups = {source_group_identity(trace["group"]) for trace in test}
    if validation_groups & test_groups:
        raise ValueError("a source group appears in both validation and test")
    candidates = []
    for threshold in thresholds:
        metrics = evaluate_videos(validation, replace(settings, threshold=threshold))
        if metrics["false_alerts_per_minute"] <= max_per_minute and metrics["event_recall"] > 0:
            candidates.append((threshold, metrics))
    if not candidates:
        return {"threshold": None, "max_false_alerts_per_minute": max_per_minute,
                "passed": False,
                "reason": "no threshold detects a validation event within the false-alert budget"}
    threshold, val_metrics = max(candidates, key=lambda candidate: (
        candidate[1]["video_balanced_accuracy"], candidate[1]["event_recall"],
        -candidate[1]["false_alerts_per_minute"], -candidate[1]["mean_alert_delay_seconds"],
        candidate[0],
    ))
    test_metrics = evaluate_videos(test, replace(settings, threshold=threshold))
    return {"threshold": threshold, "max_false_alerts_per_minute": max_per_minute,
            "validation": val_metrics, "test": test_metrics,
            "passed": (test_metrics["video_accuracy"] > 0.5
                       and test_metrics["video_balanced_accuracy"] > 0.5
                       and test_metrics["false_alerts_per_minute"] <= max_per_minute)}
