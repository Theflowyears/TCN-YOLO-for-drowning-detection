"""Event scoring uses decoded time, true event intervals, and separate source groups."""
import json

import pytest

from drone_rescue.evaluation.video_alerts import AlertSettings, calibrate_and_test, evaluate_videos
from scripts.run_joint_video import read_manifest


def _trace(group, events=(), scores=()):
    return {"group": group, "events": events, "scores": scores, "fps": 25, "frame_count": 250}


def test_duplicate_flag_never_suppresses_alerts_or_looks_ahead():
    from drone_rescue.evaluation.video_alerts import flag_overlapping_alerts
    box = (.3, .3, .5, .5)
    row = _trace("test")
    row["boxes"] = [(t, k, box) for t in (14, 17) for k in ("a", "b", "c")]
    alerts = [dict(frame_index=t, track_id=k) for t, k in ((10, "a"), (15, "b"), (21, "c"))]
    marked = flag_overlapping_alerts(row, alerts, 8.)
    assert [a["possible_duplicate_of"] for a in marked] == [None, None, 0]
    assert all("possible_duplicate_of" not in a for a in alerts)


def test_alerts_outside_events_count_as_false_and_are_not_event_hits():
    settings = AlertSettings(min_credit=1, cooldown=0)
    metrics = evaluate_videos([
        _trace("incident", [(50, 100)], [(49, "one", 0.9), (100, "one", 0.9)]),
        _trace("normal"),
    ], settings)
    assert metrics["event_recall"] == 0
    assert metrics["false_alerts"] == 2
    assert metrics["outside_event_alerts"] == 2
    assert metrics["wrong_target_alerts"] == 0
    assert metrics["background_seconds"] == 18
    assert metrics["false_alerts_per_minute"] == pytest.approx(120 / 18)


def test_wrong_person_alert_inside_event_counts_as_false():
    settings = AlertSettings(min_credit=1, cooldown=0)
    incident = _trace("incident", [(50, 100)], [(60, "bystander", 0.9), (61, "victim", 0.9)])
    victim = (0.1, 0.1, 0.2, 0.2)
    incident["event_targets"] = [[(50, victim), (99, (0.2, 0.1, 0.3, 0.2))]]
    incident["boxes"] = [(60, "bystander", (0.7, 0.7, 0.8, 0.8)), (61, "victim", victim)]
    metrics = evaluate_videos([incident, _trace("normal")], settings)
    assert metrics["event_recall"] == 1
    assert metrics["mean_alert_delay_seconds"] == pytest.approx(11 / 25)
    assert metrics["wrong_target_alerts"] == 1
    assert metrics["outside_event_alerts"] == 0
    assert metrics["false_alerts"] == 1
    incident["scores"] = incident["scores"][:1]
    metrics = evaluate_videos([incident, _trace("normal")], settings)
    assert metrics["event_recall"] == 0
    assert metrics["false_alerts"] == 1


def test_threshold_is_selected_on_validation_and_gate_uses_test():
    val = [_trace("v1", [(50, 100)], [(60, "a", 0.8)]),
           _trace("v2", (), [(60, "b", 0.6)])]
    test = [_trace("t1", [(50, 100)], [(60, "a", 0.65)]), _trace("t2")]
    result = calibrate_and_test(val, test, thresholds=[0.55, 0.7], max_per_minute=1,
                                settings=AlertSettings(min_credit=1))
    assert result["threshold"] == 0.7
    assert result["validation"]["video_accuracy"] == 1
    assert result["test"]["video_accuracy"] == 0.5
    assert result["passed"] is False


def test_calibration_rejects_reused_source_groups():
    with pytest.raises(ValueError, match="source group"):
        calibrate_and_test([_trace("video:same_mp4")], [_trace("video:same_mp4_mp4")],
                           thresholds=[0.65], max_per_minute=1)


def test_failed_calibration_reports_failure_without_a_test_verdict():
    val = [_trace("v1", [(50, 100)]), _trace("v2")]
    result = calibrate_and_test(val, [_trace("unused")], thresholds=[0.65], max_per_minute=1)
    assert result["threshold"] is None
    assert result["passed"] is False
    assert "test" not in result


def test_manifest_accepts_disjoint_intervals_from_one_video_within_a_split(tmp_path):
    manifest = tmp_path / "videos.json"
    clips = []
    for split in ("val", "test"):
        path = tmp_path / f"{split}.mp4"
        path.write_bytes(split.encode())
        clips.extend([
            {"video": path.name, "group": split, "split": split,
             "start_frame": 10, "end_frame": 30, "events": [[5, 20]]},
            {"video": path.name, "group": split, "split": split,
             "start_frame": 30, "end_frame": 60, "events": []},
        ])
    manifest.write_text(json.dumps(clips), encoding="utf-8")
    entries = read_manifest(manifest)
    assert entries[0]["video_sha256"] == entries[1]["video_sha256"]

    clips[1]["start_frame"] = 29
    manifest.write_text(json.dumps(clips), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting source intervals"):
        read_manifest(manifest)

    clips[1]["start_frame"] = 30
    clips[0]["events"] = [[15, 22]]
    manifest.write_text(json.dumps(clips), encoding="utf-8")
    with pytest.raises(ValueError, match="relative to the source interval"):
        read_manifest(manifest)

    clips[0]["events"] = [[5, 20]]
    clips[2].update(video="val.mp4", start_frame=70, end_frame=90)
    manifest.write_text(json.dumps(clips), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting source intervals"):
        read_manifest(manifest)


def test_joint_video_uses_clip_relative_decoded_frame_indices(tmp_path):
    import cv2
    import numpy as np
    from drone_rescue.inference.joint import JointScorer

    path = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (16, 16))
    assert writer.isOpened()
    try:
        for index in range(6):
            writer.write(np.full((16, 16, 3), index * 30, dtype=np.uint8))
    finally:
        writer.release()

    scorer = object.__new__(JointScorer)

    scales = []

    def score_images(frames, *, motion_frame_scale, **kwargs):
        scales.append(motion_frame_scale)
        for index, frame in frames:
            yield index, {}, [(index, "track", int(frame[0, 0, 0]) / 255)]

    scorer.score_images = score_images
    trace = scorer.score_video(path, start_frame=2, end_frame=5, stride=2)
    assert trace["frame_count"] == 3
    assert [row[0] for row in trace["scores"]] == [0, 2]
    assert trace["scores"][0][2] == pytest.approx(60 / 255, abs=0.025)
    fixed_rate = scorer.score_video(path, sample_hz=4)
    assert fixed_rate["fps"] == 10
    assert [row[0] for row in fixed_rate["scores"]] == [0, 2, 5]
    assert scales == [1.0, 3.0]
    with pytest.raises(ValueError, match="cannot be combined"):
        scorer.score_video(path, stride=2, sample_hz=4)
    assert trace["scores"][1][2] == pytest.approx(120 / 255, abs=0.025)
    with pytest.raises(ValueError, match="ended before"):
        scorer.score_video(path, start_frame=2, end_frame=7)


def test_tiled_detector_projects_tile_coordinates_and_deduplicates_boxes():
    import numpy as np
    from drone_rescue.inference.joint import predict_tiled
    from drone_rescue.tracking.geometry import Detection

    image = np.zeros((100, 200, 3), dtype=np.uint8)
    full_frame_box = (0.46, 0.46, 0.58, 0.58)

    def detector(views):
        assert [view.shape[:2] for view in views] == [(100, 200)] + [(60, 120)] * 4
        return [
            [Detection(0, full_frame_box, 0.6)], [], [], [],
            [Detection(1, (0.1, 0.1, 0.3, 0.3), 0.8)],
        ]

    detections, = predict_tiled(detector, [image])
    result, = detections
    assert result.bbox == pytest.approx(full_frame_box)
    assert result.class_id == 1
