"""Task 2/3：TrackManager。

回归锁：
- 计龄按帧号差、发生在 assign 之前；
- max_age 缺席容忍：缺席 <= max_age 轨迹存活，超龄终轨；
- 无桥接、无 _harvest：轨迹一旦终结合法终止，不得复用/接续；
- EMA 速度平滑，方向性可区分；
- 公开访问器 active_tracks()/finished_tracks()/clear_finished()。
"""
from __future__ import annotations

from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.tracker import TrackManager


def _box(x):
    return (x, 0.10, x + 0.2, 0.30)


def test_weak_boxes_only_update_established_tracks_after_strong_matching():
    manager = TrackManager(max_age=3, min_hits=1)
    strong = Detection(0, _box(.10), .8)
    weak = Detection(0, _box(.11), .05)
    stray = Detection(0, _box(.65), .05)
    assert manager.update([], 0, low_confidence=(weak,)) == []
    manager.update([strong], 1)
    assert manager.update([], 2, low_confidence=(weak,))[0].last_index == 1
    assert manager.update([strong], 3, low_confidence=(weak,))[0].last_confidence == .8
    tracks = manager.update([], 4, low_confidence=(weak, stray))
    assert len(tracks) == 1 and tracks[0].last_confidence == .05
    assert [sample.frame_index for sample in tracks[0].samples] == [1, 3, 4]


def test_id_survives_class_flip_and_short_gap():
    manager = TrackManager(max_age=3, min_hits=2, gate=0.15)
    manager.update([Detection(0, _box(0.10))], 0)
    manager.update([Detection(1, _box(0.11))], 1)
    manager.update([], 2)
    tracks = manager.update([Detection(1, _box(0.12))], 3)
    assert len(tracks) == 1
    assert tracks[0].hits >= 2
    assert [s.class_id for s in tracks[0].samples] == [0, 1, 1]
    assert [s.frame_index for s in tracks[0].samples] == [0, 1, 3]


def test_min_hits_suppresses_unconfirmed_tracks():
    manager = TrackManager(max_age=1, min_hits=3, gate=0.15)
    assert manager.update([Detection(1, _box(0.10))], 0) == []
    assert manager.update([Detection(1, _box(0.11))], 1) == []
    assert len(manager.update([Detection(1, _box(0.12))], 2)) == 1


def test_evicts_after_max_age_absences():
    manager = TrackManager(max_age=2, min_hits=1, gate=0.15)
    manager.update([Detection(1, _box(0.10))], 0)
    assert len(manager.update([], 1)) == 1
    assert len(manager.update([], 2)) == 1
    assert manager.update([], 3) == []
    assert manager.active_track_ids() == set()


def test_two_targets_keep_separate_ids():
    manager = TrackManager(max_age=3, min_hits=1, gate=0.15)
    frame = [Detection(1, _box(0.05)), Detection(0, _box(0.60))]
    manager.update(frame, 0)
    second = manager.update(frame, 1)
    assert len(second) == 2
    assert len({t.track_id for t in second}) == 2


def test_absence_ages_by_frame_delta_not_call_count():
    sparse = TrackManager(max_age=3, min_hits=1, gate=0.15)
    sparse.update([Detection(0, _box(0.10))], 0)
    sparse.update([Detection(0, _box(0.11))], 1)
    tracks = sparse.update([Detection(0, _box(0.12))], 10)
    assert len(tracks) == 1
    assert [s.frame_index for s in tracks[0].samples] == [10]
    assert sparse.active_track_ids() == {tracks[0].track_id}
    assert [[s.frame_index for s in t.samples] for t in sparse.finished_tracks()] == [[0, 1]]

    online = TrackManager(max_age=3, min_hits=1, gate=0.15, id_prefix="live:")
    seen = {0: _box(0.10), 1: _box(0.11), 10: _box(0.12)}
    for index in range(11):
        online.update([Detection(0, seen[index])] if index in seen else [], index)
    assert [[s.frame_index for s in t.samples] for t in online.finished_tracks()] == [[0, 1]]
    assert [[s.frame_index for s in t.samples] for t in online.active_tracks()] == [[10]]

    within = TrackManager(max_age=3, min_hits=1, gate=0.15)
    within.update([Detection(0, _box(0.10))], 0)
    within.update([Detection(0, _box(0.11))], 1)
    kept = within.update([Detection(0, _box(0.12))], 3)
    assert len(kept) == 1
    assert [s.frame_index for s in kept[0].samples] == [0, 1, 3]
    assert within.finished_tracks() == []


def test_finished_tracks_are_public_and_clearable():
    manager = TrackManager(max_age=0, min_hits=1, gate=0.15)
    assert len(manager.update([Detection(0, _box(0.10))], 0)) == 1
    second = manager.update([Detection(0, _box(0.60))], 1)
    assert [t.track_id for t in second] == ["1"]
    assert [t.track_id for t in manager.finished_tracks()] == ["0"]
    assert [s.frame_index for s in manager.finished_tracks()[0].samples] == [0]
    assert manager.active_track_ids() == {"1"}
    manager.clear_finished()
    assert manager.finished_tracks() == []
    assert [t.track_id for t in manager.active_tracks()] == ["1"]
