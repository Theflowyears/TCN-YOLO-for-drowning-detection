"""轨迹 → 轨迹段（tracklet）适配器（Task 3：缺陷 1 闭合后的纯视图）。

- ``track_to_tracklet`` 不改原 Track 数据，类别序列逐帧保留；
- ``build_tracklets`` 用 TrackManager 的公开访问器重建轨迹，不补空更新：离线
  只在标注帧调用 update，空洞由真实帧号差计龄看见，与在线逐帧调用共用同一机制。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from drone_rescue.temporal.windows import FrameSample, Tracklet
from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.tracker import Track, TrackManager


@dataclass
class AnnotatedFrame:
    frame_key: str
    source_group: str
    split: str
    frame_index: int
    image_path: Path
    detections: list[Detection]


def track_to_tracklet(track: Track) -> dict:
    """适配视图：含 track_id / boxes / frame_indices / classes（全部是拷贝）。"""
    return {
        "track_id": track.track_id,
        "boxes": [tuple(observation.bbox) for observation in track.samples],
        "frame_indices": [observation.frame_index for observation in track.samples],
        "classes": [observation.class_id for observation in track.samples],
        "confidences": [observation.confidence for observation in track.samples],
    }


def build_tracklets(
    frames: list[AnnotatedFrame],
    iou_threshold: float = 0.15,
    max_gap: int = 3,
    min_frames: int = 4,
) -> list[Tracklet]:
    """按源组把标注帧重建为轨迹；``iou_threshold`` 复用为关联 gate。"""
    by_group: dict[str, list[AnnotatedFrame]] = {}
    for frame in frames:
        by_group.setdefault(frame.source_group, []).append(frame)

    tracklets: list[Tracklet] = []
    for group, group_frames in sorted(by_group.items()):
        ordered = sorted(group_frames, key=lambda item: item.frame_index)
        indices = [frame.frame_index for frame in ordered]
        if len(indices) != len(set(indices)):
            raise ValueError(f"duplicate frame indices in group: {group}")
        by_index = {frame.frame_index: frame for frame in ordered}
        manager = TrackManager(
            max_age=max_gap, min_hits=1, gate=iou_threshold, id_prefix=f"{group}:"
        )
        for frame in ordered:
            manager.update(frame.detections, frame.frame_index)

        for track in [*manager.finished_tracks(), *manager.active_tracks()]:
            if len(track.samples) < min_frames:
                continue
            first_frame = by_index[track.samples[0].frame_index]
            tracklets.append(
                Tracklet(
                    track_id=track.track_id,
                    source_group=group,
                    split=first_frame.split,
                    class_id=track.samples[-1].class_id,
                    samples=[
                        FrameSample(
                            frame_key=by_index[observation.frame_index].frame_key,
                            image_path=by_index[observation.frame_index].image_path,
                            bbox=observation.bbox,
                            frame_index=observation.frame_index,
                            class_id=observation.class_id,
                        )
                        for observation in track.samples
                    ],
                )
            )
    return tracklets
