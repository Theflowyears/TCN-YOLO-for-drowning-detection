"""跟踪机制度量（Task 22）——只验机制，不主张精度。"""
from __future__ import annotations

from collections import Counter

from drone_rescue.tracking.tracklets import build_tracklets


def measure_tracking(
    frames,
    iou_threshold: float = 0.15,
    max_gap: int = 3,
    min_frames: int = 1,
) -> dict:
    """重建轨迹并统计机制指标。

    ``transition_ratio`` = 含类别变化的轨迹 / 轨迹数，是缺陷 1（类别锁关联）的直接
    证据；不得把含类别变化的轨迹数表述为溺水事件次数（原仓库台账：62 是上界）。
    """
    tracklets = build_tracklets(
        frames, iou_threshold=iou_threshold, max_gap=max_gap, min_frames=min_frames
    )
    transitions = 0
    gaps = 0
    class_samples = Counter()
    per_group = Counter()
    lengths = []
    for tracklet in tracklets:
        classes = [sample.class_id for sample in tracklet.samples]
        class_samples.update(classes)
        per_group[tracklet.source_group] += 1
        lengths.append(len(tracklet.samples))
        if len(set(classes)) > 1:
            transitions += 1
        indices = [sample.frame_index for sample in tracklet.samples]
        if any(b - a > 1 for a, b in zip(indices, indices[1:])):
            gaps += 1
    total = len(tracklets)
    return {
        "tracks": total,
        "tracks_with_class_transition": transitions,
        "transition_ratio": (transitions / total) if total else 0.0,
        "tracks_with_gaps": gaps,
        "per_group_tracks": dict(sorted(per_group.items())),
        "class_samples": {str(k): v for k, v in sorted(class_samples.items())},
        "track_lengths": lengths,
        "claim_scope": "mechanism_only",
    }
