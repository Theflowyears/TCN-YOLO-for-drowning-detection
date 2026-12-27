"""无头烟雾：单 Person 类、缺时序证据、legacy 检测支兜底。"""
from __future__ import annotations

from drone_rescue.inference.smoke import SmokeConfig, run_smoke
from drone_rescue.tracking.geometry import Detection


def _box(x=0.10):
    return (x, 0.10, x + 0.2, 0.30)


def _frames(count, class_id=0, probability=0.9, confidence=0.95):
    return [
        {"detections": [Detection(class_id, _box(), confidence)], "tcn_probability": probability}
        for _ in range(count)
    ]


def test_person_agnostic_single_class_alerts_with_temporal_evidence():
    config = SmokeConfig(min_credit=2, min_length=1, cooldown_seconds=1e9)
    result = run_smoke(_frames(5), config)
    assert result["first_alert_frame"] == 1
    assert len(result["alerts"]) == 1
    assert result["alerts"][0]["evidence_state"] == "temporal"


def test_person_agnostic_missing_evidence_never_alerts():
    config = SmokeConfig(min_credit=1, min_length=1, cooldown_seconds=0.0)
    result = run_smoke(_frames(6, probability=None, confidence=0.99), config)
    assert result["alerts"] == []
    assert result["first_alert_frame"] is None
    assert result["evidence_counts"] == {"temporal": 0, "none": 6}


def test_person_confidence_cannot_raise_a_normal_temporal_score_to_alert():
    config = SmokeConfig(min_credit=1, min_length=1)
    result = run_smoke(_frames(4, probability=0.4, confidence=0.99), config)
    assert result["alerts"] == []
    assert result["evidence_counts"] == {"temporal": 4, "none": 0}


def test_legacy_detector_only_evidence_can_alert():
    config = SmokeConfig(
        detection_mode="legacy_3class", min_credit=2, min_length=1,
        cooldown_seconds=1e9,
    )
    result = run_smoke(_frames(4, class_id=1, probability=None), config)
    assert result["first_alert_frame"] == 1
    assert result["alerts"][0]["evidence_state"] == "none"


def test_alert_uses_probability_and_cooldown_in_real_frames():
    config = SmokeConfig(min_credit=1, fps=25, cooldown_seconds=1)
    result = run_smoke(_frames(51, probability=0.655, confidence=0.655), config)
    assert [alert["frame_index"] for alert in result["alerts"]] == [0, 25, 50]
    assert all(0.65 < alert["risk"] < 0.66 for alert in result["alerts"])


def test_legacy_missing_detection_cannot_reuse_stale_confidence():
    config = SmokeConfig(detection_mode="legacy_3class", min_credit=2)
    result = run_smoke(_frames(1, class_id=1, probability=None) + [{"detections": []}], config)
    assert result["alerts"] == []
