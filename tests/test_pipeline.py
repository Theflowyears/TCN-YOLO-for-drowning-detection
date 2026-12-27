"""Task 14：管线融合 + detection_mode（含 §6.2.1 缺证据语义）。

回归锁：
- 单 Person 类输入下告警链仍可触发（_is_drowning 恒 False 的静默失效是硬回归锁）；
- detection_mode 两态候选集可区分；
- log-odds 融合带 w 因子：fuse_scores 对 w 单调；
- 缺时序证据默认**不打分**（§6.2.1）；legacy 显式请求才允许检测支兜底，且仍标 none。
"""
from __future__ import annotations

import math

import pytest

from drone_rescue.alerts import AlertStateMachine
from drone_rescue.pipeline import (
    candidates_for,
    fuse_scores,
    logit,
    resolve_detection_mode,
)
from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.tracker import TrackManager


def _box(x):
    return (x, 0.10, x + 0.2, 0.30)


def test_single_person_class_still_alerts():
    manager = TrackManager(max_age=3, min_hits=1, gate=0.15)
    machine = AlertStateMachine(
        threshold=0.65, min_credit=2, decay_per_frame=0.5,
        cooldown=1e9, min_length=1, reset_below=0.4, fps=25.0,
    )
    alerts = 0
    for frame_index in range(5):
        tracks = manager.update([Detection(0, _box(0.10))], frame_index)
        candidates = candidates_for("person_agnostic", tracks, min_hits=1)
        assert candidates, "single Person class must not produce an empty candidate set"
        fused = fuse_scores(logit(0.9), logit(0.95), 0.6)
        assert fused.evidence_state == "temporal"
        if machine.update("person", fused.probability, frame_index):
            alerts += 1
    assert alerts == 1


def test_detection_modes_distinct():
    manager = TrackManager(max_age=3, min_hits=1, gate=0.15)
    tracks = manager.update([Detection(0, _box(0.10))], 0)
    assert candidates_for("legacy_3class", tracks, min_hits=1) == {}
    assert set(candidates_for("person_agnostic", tracks, min_hits=1)) == {
        track.track_id for track in tracks
    }

    manager = TrackManager(max_age=3, min_hits=1, gate=0.15)
    tracks = manager.update([Detection(1, _box(0.10))], 0)
    assert set(candidates_for("legacy_3class", tracks, min_hits=1)) == {
        track.track_id for track in tracks
    }


def test_resolve_detection_mode():
    assert resolve_detection_mode(3) == "legacy_3class"
    assert resolve_detection_mode(1) == "person_agnostic"
    with pytest.raises(ValueError):
        resolve_detection_mode(2)


def test_candidates_for_rejects_auto_and_unknown():
    with pytest.raises(ValueError):
        candidates_for("auto", [], min_hits=1)
    with pytest.raises(ValueError):
        candidates_for("nonsense", [], min_hits=1)


def test_fusion_respects_w_factor():
    yolo_logit, tcn_logit = logit(0.2), logit(0.9)
    scores = [
        fuse_scores(tcn_logit, yolo_logit, w).score for w in (0.0, 0.3, 0.6, 1.0)
    ]
    assert all(left < right for left, right in zip(scores, scores[1:]))
    assert scores[0] == pytest.approx(yolo_logit)
    assert scores[-1] == pytest.approx(tcn_logit)


def test_missing_temporal_branch_is_unscored_by_default():
    # §6.2.1：缺时序证据不打分；检测支兜底必须显式请求，且仍标 evidence_state=none。
    missing = fuse_scores(None, logit(0.8), 0.6)
    assert missing.score is None
    assert missing.evidence_state == "none"

    legacy = fuse_scores(None, logit(0.8), 0.6, detector_only_fallback=True)
    assert legacy.score == pytest.approx(logit(0.8))
    assert legacy.evidence_state == "none"


def test_logit_roundtrip_and_clamping():
    assert logit(0.5) == pytest.approx(0.0)
    assert math.isfinite(logit(0.0))
    assert math.isfinite(logit(1.0))
    assert logit(0.9) == pytest.approx(math.log(0.9 / 0.1))
