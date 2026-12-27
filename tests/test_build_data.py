"""Task 6：标注帧 → TCN payload 的端到端数据链路。"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from drone_rescue.data.build import (
    build_payload_from_frames,
    concat_payloads,
    subset_payload,
)
from drone_rescue.temporal.features import KINEMATICS_DIM
from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.tracklets import AnnotatedFrame
from drone_rescue.training.train import TrainConfig, load_feature_payload, train_cv


def _frames(tmp_path: Path):
    frames = []
    for group_index, class_id in enumerate((0, 0, 1, 1)):
        for frame_index in range(4):
            x = 0.10 + 0.01 * frame_index
            frames.append(
                AnnotatedFrame(
                    frame_key=f"video{group_index}-{frame_index}",
                    source_group=f"video:{group_index}",
                    split="train",
                    frame_index=frame_index,
                    image_path=tmp_path / f"{group_index}_{frame_index}.jpg",
                    detections=[Detection(class_id, (x, 0.10, x + 0.2, 0.30))],
                )
            )
    return frames


def test_build_payload_from_frames_is_variable_length_safe(tmp_path: Path):
    payload, windows, summary = build_payload_from_frames(
        _frames(tmp_path), window=6, stride=2, min_frames=4
    )
    assert len(windows) == 4
    assert all(item.length == 4 for item in windows)
    assert payload["features"].shape == (16, KINEMATICS_DIM)
    assert payload["mask"].shape == (4, 6)
    assert payload["mask"][:, :4].all() and not payload["mask"][:, 4:].any()
    assert payload["lengths"].tolist() == [4, 4, 4, 4]
    assert payload["labels"].tolist() == [0, 0, 1, 1]
    assert payload["groups"] == ["video:0", "video:1", "video:2", "video:3"]
    assert summary["tracks"] == 4
    assert summary["feature_dim"] == KINEMATICS_DIM


def test_built_payload_trains_with_fold_averaging(tmp_path: Path):
    payload, _windows, _summary = build_payload_from_frames(
        _frames(tmp_path), window=6, stride=2, min_frames=4
    )
    path = tmp_path / "features.pt"
    torch.save(payload, path)
    loaded = load_feature_payload(path)
    cfg = TrainConfig(
        folds=2, epochs=2, seed=7, device="cpu", batch_size=8,
        hidden_dim=8, dilations=(1, 2), patience=2,
    )
    state, report = train_cv(loaded, cfg)
    assert state
    assert report["folds_trained"] >= 1
    assert all(size < 4 for size in report["fold_train_sizes"])


def test_group_spanning_splits_is_rejected(tmp_path: Path):
    frames = _frames(tmp_path)
    frames[1].split = "val"
    with pytest.raises(ValueError, match="multiple splits"):
        build_payload_from_frames(frames, window=6, min_frames=4)


def test_subset_payload_slices_compact_rows(tmp_path: Path):
    frames = _frames(tmp_path)
    for frame in frames[8:12]:
        frame.split = "val"
    for frame in frames[12:16]:
        frame.split = "test"
    payload, _windows, _summary = build_payload_from_frames(
        frames, window=6, stride=2, min_frames=4
    )
    train = subset_payload(payload, {"train"})
    assert train["features"].shape == (8, KINEMATICS_DIM)
    assert train["frame_y"].shape == (8,)
    assert train["labels"].tolist() == [0, 0]
    assert train["splits"] == ["train", "train"]
    test = subset_payload(payload, {"test"})
    assert test["features"].shape == (4, KINEMATICS_DIM)
    assert test["frame_y"].shape == (4,)
    assert test["labels"].tolist() == [1]
    assert test["mask"].shape == (1, 6)


def test_concat_payloads_keeps_window_alignment(tmp_path: Path):
    frames = _frames(tmp_path)
    for frame in frames[8:12]:
        frame.split = "val"
    payload, _windows, _summary = build_payload_from_frames(
        frames, window=6, stride=2, min_frames=4
    )
    train = subset_payload(payload, {"train"})
    val = subset_payload(payload, {"val"})
    merged = concat_payloads([train, val])
    assert merged["features"].shape == (16, KINEMATICS_DIM)
    assert merged["frame_y"].shape == (16,)
    assert merged["mask"].shape == (4, 6)
    assert merged["labels"].tolist() == [0, 0, 1, 1]
    assert merged["splits"] == ["train", "train", "train", "val"]
