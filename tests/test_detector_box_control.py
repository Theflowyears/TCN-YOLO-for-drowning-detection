"""Transfer ground truth only to an overlapping detector box."""
from scripts.build_detector_tcn_data import match_labeled_boxes
from scripts.evaluate_joint_frames import grade_rows

import pytest
import torch

from drone_rescue.inference.joint import JointScorer
from drone_rescue.pipeline import FusedScore, detector_log_odds
from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.tracker import TrackManager


def test_detector_boxes_keep_geometry_and_annotation_labels_separate():
    labels = [Detection(1, (0.1, 0.1, 0.4, 0.4)), Detection(0, (0.6, 0.6, 0.9, 0.9))]
    overlapping = Detection(0, (0.1, 0.1, 0.42, 0.4), 0.83)
    unmatched = Detection(1, (0.45, 0.45, 0.53, 0.53), 0.91)
    assert match_labeled_boxes(labels, [overlapping, unmatched], 0.5) == [
        Detection(1, overlapping.bbox, overlapping.confidence)
    ]


def test_sparse_accuracy_counts_abstained_swimmers_as_unrecognized():
    result = grade_rows([(0, False, None), (0, True, 0.3), (1, True, 0.8)], threshold=0.5)
    assert result["correct"] == [1, 1]
    assert result["balanced_accuracy"] == 0.75
    assert result["scored"] == [1, 1]
    assert result["temporal_coverage"] == pytest.approx(2 / 3)
    assert result["accuracy_on_scored"] == 1.0


def test_sparse_group_report_supports_a_single_annotated_class():
    result = grade_rows([(1, True, 0.9), (1, False, None)], 0.5, require_both_classes=False)
    assert result["accuracy"] == result["positive_recall"] == 0.5
    assert result["balanced_accuracy"] is None
    assert result["missed_localization"] == [0, 1]
    assert result["missing_temporal_score"] == result["incorrect_state"] == [0, 0]


def test_three_class_detector_confidence_supports_its_predicted_state():
    assert detector_log_odds(0.9, 0, class_aware=True) < 0
    assert detector_log_odds(0.9, 2, class_aware=True) < 0
    assert detector_log_odds(0.9, 1, class_aware=True) > 0


def test_joint_readout_blends_last_observed_frame_and_window_logits():
    def temporal(inputs, mask):
        return torch.tensor([[0.0, 0.0]]), torch.tensor(
            [[[0.0, -5.0], [0.0, 2.0], [0.0, 9.0], [0.0, 9.0]]]
        )

    scorer = JointScorer.__new__(JointScorer)
    scorer.backbone = None
    scorer.device = torch.device("cpu")
    scorer.window = 4
    scorer.min_length = 2
    scorer.feature_dim = 8
    scorer.temporal = temporal
    scorer.temperature = scorer.detector_temperature = 1.0
    scorer.class_aware = False
    scorer.fusion_weight = 0.6
    scorer.frame_score_weight = 0.5
    manager = TrackManager(min_hits=1)
    box = Detection(0, (0.2, 0.2, 0.4, 0.4), 0.99)
    histories = {}
    assert scorer._score_frame(None, 0, manager.update([box], 0), histories) == []
    (_, _, risk), = scorer._score_frame(None, 1, manager.update([box], 1), histories)
    assert risk == pytest.approx(FusedScore(1.0, "temporal").probability)
