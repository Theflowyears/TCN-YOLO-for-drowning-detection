"""Task 21：video registry 的显式标签与覆盖检查。"""
from __future__ import annotations

from pathlib import Path

import pytest

from drone_rescue.data.video_registry import (
    build_registry,
    discover_videos,
    validate_coverage,
)


def _touch(root: Path, relative: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-video")
    return path


def test_keys_include_parent_directories_to_avoid_collision(tmp_path: Path):
    _touch(tmp_path, "caitou/drowning_001.mp4")
    _touch(tmp_path, "randhana/drowning_001.mp4")
    registry = build_registry([
        {"path": "caitou/drowning_001.mp4", "label": "drowning", "split": "train"},
        {"path": "randhana/drowning_001.mp4", "label": "normal", "split": "val"},
    ], videos_root=tmp_path)
    keys = {item["key"] for item in registry["videos"]}
    assert keys == {"caitou/drowning_001", "randhana/drowning_001"}
    assert registry["label_counts"] == {"drowning": 1, "normal": 1}


def test_duplicate_key_or_path_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="duplicate video registry key"):
        build_registry([
            {"key": "same", "path": "a.mp4", "label": "drowning", "split": "train"},
            {"key": "same", "path": "b.mp4", "label": "normal", "split": "train"},
        ])
    with pytest.raises(ValueError, match="duplicate video path"):
        build_registry([
            {"key": "k1", "path": "a.mp4", "label": "drowning", "split": "train"},
            {"key": "k2", "path": "a.mp4", "label": "normal", "split": "train"},
        ])


def test_invalid_label_and_split_are_rejected():
    with pytest.raises(ValueError, match="invalid video label"):
        build_registry([{"path": "a.mp4", "label": "maybe", "split": "train"}])
    with pytest.raises(ValueError, match="invalid split"):
        build_registry([{"path": "a.mp4", "label": "drowning", "split": "dev"}])


def test_coverage_rejects_silently_dropped_videos(tmp_path: Path):
    _touch(tmp_path, "a.mp4")
    _touch(tmp_path, "test.mp4")
    _touch(tmp_path, "both2.mp4")
    assert len(discover_videos(tmp_path)) == 3
    registry = build_registry(
        [{"path": "a.mp4", "label": "drowning", "split": "train"}],
        videos_root=tmp_path,
    )
    with pytest.raises(ValueError, match="test.mp4"):
        validate_coverage(tmp_path, registry)
