"""Task 3：轨迹 → tracklet 适配器。

回归锁：
- 适配视图逐帧保留类别序列（含类别变化的轨迹是溺水信号，不得折叠）；
- 适配器不得修改原 Track 数据（纯视图/拷贝语义）；
- build_tracklets 用 TrackManager 公开访问器重建轨迹，不碰私有状态。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.tracklets import (
    AnnotatedFrame,
    build_tracklets,
    track_to_tracklet,
)
from drone_rescue.tracking.tracker import TrackManager


def _box(x):
    return (x, 0.10, x + 0.2, 0.30)


def _track_with_class_flip():
    manager = TrackManager(max_age=3, min_hits=1, gate=0.15, id_prefix="g:")
    manager.update([Detection(0, _box(0.10))], 0)
    manager.update([Detection(1, _box(0.11))], 1)
    manager.update([], 2)
    tracks = manager.update([Detection(1, _box(0.12))], 3)
    assert tracks
    return tracks[0]


def test_tracklet_view_preserves_per_frame_classes():
    view = track_to_tracklet(_track_with_class_flip())
    assert view["track_id"] == "g:0"
    assert view["classes"] == [0, 1, 1]
    assert view["frame_indices"] == [0, 1, 3]
    assert view["boxes"] == [_box(0.10), _box(0.11), _box(0.12)]


def test_adapter_does_not_mutate_track():
    track = _track_with_class_flip()
    before = [(s.frame_index, s.bbox, s.class_id) for s in track.samples]
    view = track_to_tracklet(track)
    view["classes"][0] = 2
    view["boxes"].append((0.0, 0.0, 0.1, 0.1))
    view["frame_indices"].clear()
    after = [(s.frame_index, s.bbox, s.class_id) for s in track.samples]
    assert after == before


def test_build_tracklets_reconstructs_from_annotated_frames(tmp_path: Path):
    frames = [
        AnnotatedFrame(
            frame_key=f"video-{index}",
            source_group="video:demo",
            split="train",
            frame_index=index,
            image_path=tmp_path / f"{index}.jpg",
            detections=[Detection(0 if index < 2 else 1, _box(0.10 + 0.01 * index))],
        )
        for index in range(4)
    ]
    tracklets = build_tracklets(frames, iou_threshold=0.15, max_gap=3, min_frames=4)
    assert len(tracklets) == 1
    tracklet = tracklets[0]
    assert tracklet.source_group == "video:demo"
    assert tracklet.split == "train"
    assert [sample.class_id for sample in tracklet.samples] == [0, 0, 1, 1]
    assert [sample.frame_index for sample in tracklet.samples] == [0, 1, 2, 3]
    assert tracklet.class_id == 1


def test_build_tracklets_rejects_duplicate_frame_indices(tmp_path: Path):
    frame = AnnotatedFrame(
        frame_key="video-0",
        source_group="video:demo",
        split="train",
        frame_index=0,
        image_path=tmp_path / "0.jpg",
        detections=[Detection(0, _box(0.10))],
    )
    with pytest.raises(ValueError, match="duplicate frame"):
        build_tracklets([frame, frame], min_frames=1)
