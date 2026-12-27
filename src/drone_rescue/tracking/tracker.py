"""TrackManager（Task 2/3；与原仓库 8facbe2 + c9f809b 修复轮同口径）。

硬约束：
- 计龄按**帧号差**、且发生在 ``assign`` **之前**：缺席已超 ``max_age`` 的轨迹在
  关联看到它之前就已结束，否则空洞两端几何相邻的检测会把它续上；
- ``max_age`` 缺席容忍，超龄终轨；不做跨轨桥接、无 ``_harvest`` 私有通道；
- 速度用 EMA 平滑（单步差分会让一帧溅水直接污染速度项）；
- 对外只经公开访问器：``active_tracks()`` / ``finished_tracks()`` / ``clear_finished()``；
- 关联不锁类别，Swimming→Drowning 转变留在同一条轨迹内。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .association import MotionState, assign
from .geometry import Detection, Box, centroid


@dataclass(frozen=True)
class TrackObservation:
    frame_index: int
    bbox: Box
    class_id: int
    confidence: float = 1.0


@dataclass
class Track:
    track_id: str
    bbox: Box
    velocity: tuple[float, float] = (0.0, 0.0)
    hits: int = 0
    age: int = 0
    last_confidence: float = 0.0
    samples: list[TrackObservation] = field(default_factory=list)

    @property
    def last_index(self) -> int:
        return self.samples[-1].frame_index if self.samples else 0


class TrackManager:
    def __init__(
        self,
        max_age: int = 3,
        min_hits: int = 2,
        gate: float = 0.15,
        id_prefix: str = "",
        max_area_ratio: float | None = None,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.gate = gate
        self.id_prefix = id_prefix
        self.max_area_ratio = max_area_ratio
        self._tracks: dict[str, Track] = {}
        self._finished: list[Track] = []
        self._next_id = 0

    def _state(self, track: Track) -> MotionState:
        return MotionState(
            bbox=track.bbox, velocity=track.velocity, last_index=track.last_index
        )

    def _age_and_evict(self, frame_index: int) -> None:
        for track in list(self._tracks.values()):
            absence = frame_index - track.last_index
            track.age = absence
            if absence > self.max_age:
                self._tracks.pop(track.track_id, None)
                self._finished.append(track)

    def update(self, detections: list[Detection], frame_index: int, *,
               low_confidence: tuple[Detection, ...] = ()) -> list[Track]:
        self._age_and_evict(frame_index)
        tracks = list(self._tracks.values())
        pairs = assign(
            [self._state(track) for track in tracks],
            detections,
            frame_index,
            gate=self.gate,
            max_area_ratio=self.max_area_ratio,
        )
        matched = {j for _, j in pairs}
        if low_confidence:
            assigned = {i for i, _ in pairs}
            available = [i for i, track in enumerate(tracks)
                         if i not in assigned and track.hits >= max(2, self.min_hits)]
            low_pairs = assign([self._state(tracks[i]) for i in available], list(low_confidence),
                               frame_index, gate=max(.35, self.gate), min_iou=.25,
                               max_area_ratio=self.max_area_ratio)
            pairs.extend((available[i], len(detections) + j) for i, j in low_pairs)

        for i, j in pairs:
            detection = detections[j] if j < len(detections) else low_confidence[j - len(detections)]
            track = tracks[i]
            previous = centroid(track.bbox)
            steps = max(frame_index - track.last_index, 1)
            new_center = centroid(detection.bbox)
            instantaneous = (
                (new_center[0] - previous[0]) / steps,
                (new_center[1] - previous[1]) / steps,
            )
            alpha = 0.4
            track.velocity = tuple(
                alpha * new + (1 - alpha) * old
                for new, old in zip(instantaneous, track.velocity)
            )
            track.bbox = detection.bbox
            track.hits += 1
            track.age = 0
            track.last_confidence = detection.confidence
            track.samples.append(
                TrackObservation(
                    frame_index, detection.bbox, detection.class_id, detection.confidence
                )
            )

        for j, detection in enumerate(detections):
            if j in matched:
                continue
            track_id = f"{self.id_prefix}{self._next_id}"
            self._next_id += 1
            self._tracks[track_id] = Track(
                track_id=track_id,
                bbox=detection.bbox,
                hits=1,
                last_confidence=detection.confidence,
                samples=[
                    TrackObservation(
                        frame_index, detection.bbox, detection.class_id,
                        detection.confidence,
                    )
                ],
            )

        return [track for track in self._tracks.values() if track.hits >= self.min_hits]

    def active_track_ids(self) -> set[str]:
        return set(self._tracks)

    def active_tracks(self) -> list[Track]:
        return list(self._tracks.values())

    def finished_tracks(self) -> list[Track]:
        return list(self._finished)

    def clear_finished(self) -> None:
        self._finished.clear()
