"""Tracking mechanics：类别变化与空洞是机制证据，不是精度主张。"""
from __future__ import annotations

from pathlib import Path

from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.mechanics import measure_tracking
from drone_rescue.tracking.tracklets import AnnotatedFrame


def _frame(index, class_id, x, split="train"):
    return AnnotatedFrame(
        frame_key=f"video-{index}",
        source_group="video:demo",
        split=split,
        frame_index=index,
        image_path=Path(f"{index}.jpg"),
        detections=[Detection(class_id, (x, 0.10, x + 0.2, 0.30))],
    )


def test_transition_and_gap_are_measured():
    frames = [
        _frame(0, 0, 0.10),
        _frame(1, 0, 0.11),
        _frame(4, 1, 0.13),
        _frame(5, 1, 0.14),
    ]
    result = measure_tracking(frames, max_gap=3, min_frames=1)
    assert result["tracks"] == 1
    assert result["tracks_with_class_transition"] == 1
    assert result["transition_ratio"] == 1.0
    assert result["tracks_with_gaps"] == 1
    assert result["claim_scope"] == "mechanism_only"
    assert result["class_samples"] == {"0": 2, "1": 2}
