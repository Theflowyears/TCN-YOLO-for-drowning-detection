"""Task 1：无类别锁几何关联 + 最优指派。

回归锁：
- 类别变化（0↔1）不得阻断关联 —— 类别是溺水信号不是身份信号；
- 同帧多检测按最优指派（非贪心）；
- 门控外不配对；
- 外推框按盒尺寸限幅，陈旧速度不得否决真实位置。
"""
from __future__ import annotations

from drone_rescue.tracking.association import MotionState, assign, match_score
from drone_rescue.tracking.geometry import Detection


def _state(bbox, velocity=(0.0, 0.0), last_index=0):
    return MotionState(bbox=bbox, velocity=velocity, last_index=last_index)


def test_class_change_does_not_break_matching():
    track = _state((0.10, 0.10, 0.30, 0.30), last_index=0)
    det = Detection(1, (0.11, 0.10, 0.31, 0.30))
    assert assign([track], [det], frame_index=1, gate=0.3) == [(0, 0)]


def test_far_apart_boxes_are_not_matched():
    track = _state((0.10, 0.10, 0.30, 0.30))
    det = Detection(1, (0.70, 0.70, 0.90, 0.90))
    assert match_score(track, det, frame_index=1) == 0.0
    assert assign([track], [det], frame_index=1, gate=0.3) == []


def test_velocity_term_prefers_detection_nearest_predicted_center():
    track = _state((0.10, 0.10, 0.30, 0.30), velocity=(0.02, 0.0), last_index=0)
    ahead = Detection(1, (0.14, 0.10, 0.34, 0.30))
    behind = Detection(1, (0.08, 0.10, 0.28, 0.30))
    assert match_score(track, ahead, 1) > match_score(track, behind, 1)


def test_assignment_is_optimal_not_greedy():
    # 该几何刻意构造出贪心陷阱（数值为原仓库实现实测）。
    t0 = _state((0.364, 0.1, 0.556, 0.3))
    t1 = _state((0.367, 0.1, 0.678, 0.3))
    d0 = Detection(1, (0.316, 0.1, 0.599, 0.3))
    d1 = Detection(1, (0.379, 0.1, 0.494, 0.3))
    pairs = assign([t0, t1], [d0, d1], frame_index=1, gate=0.3)
    assert sorted(pairs) == [(0, 1), (1, 0)]

    scores = [[match_score(ts, ds, 1) for ds in (d0, d1)] for ts in (t0, t1)]
    remaining_tracks, remaining_dets, greedy_total = {0, 1}, {0, 1}, 0.0
    for value, i, j in sorted(
        ((scores[i][j], i, j) for i in (0, 1) for j in (0, 1)), reverse=True
    ):
        if i in remaining_tracks and j in remaining_dets and value >= 0.3:
            greedy_total += value
            remaining_tracks.discard(i)
            remaining_dets.discard(j)
    optimal_total = sum(scores[i][j] for i, j in pairs)
    assert optimal_total > greedy_total + 1e-9, (optimal_total, greedy_total)


def test_stopped_target_still_matches_its_own_last_position():
    track = _state((0.10, 0.10, 0.30, 0.30), velocity=(0.05, 0), last_index=0)
    still_there = Detection(1, (0.10, 0.10, 0.30, 0.30))
    assert match_score(track, still_there, frame_index=4) > 0.5
    assert assign([track], [still_there], frame_index=4, gate=0.3) == [(0, 0)]


def test_extrapolation_is_clamped_by_box_size():
    track = _state((0.10, 0.10, 0.30, 0.30), velocity=(0.05, 0), last_index=0)
    far_off_image = Detection(1, (0.60, 0.10, 0.80, 0.30))
    assert match_score(track, far_off_image, frame_index=300) < 0.3


def test_two_stationary_targets_do_not_exchange_ids():
    a = _state((0.10, 0.10, 0.30, 0.30), velocity=(0.05, 0), last_index=0)
    b = _state((0.24, 0.10, 0.44, 0.30))
    det_a = Detection(1, (0.10, 0.10, 0.30, 0.30))
    det_b = Detection(1, (0.24, 0.10, 0.44, 0.30))
    assert sorted(assign([a, b], [det_a, det_b], frame_index=4, gate=0.3)) == [
        (0, 0), (1, 1)
    ]


def test_score_is_invariant_under_class_relabelling():
    track = _state((0.10, 0.10, 0.30, 0.30))
    bbox = (0.12, 0.10, 0.32, 0.30)
    assert match_score(track, Detection(0, bbox), 1) == match_score(
        track, Detection(2, bbox), 1
    )
