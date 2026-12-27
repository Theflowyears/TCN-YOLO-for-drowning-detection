"""数据入口：manifest / YOLO 标签解析。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from drone_rescue.data.manifest import (
    load_annotated_frames,
    parse_label_file,
    parse_video_frame,
    read_manifest,
)


def test_parse_video_frame():
    assert parse_video_frame("drowning1_mp4-12") == ("drowning1_mp4", 12)
    assert parse_video_frame("image3722") is None


def test_parse_label_file_filters_invalid_and_clips(tmp_path: Path):
    path = tmp_path / "labels.txt"
    path.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "1.0 0.2 0.2 0.1 0.1\n"
        "2 1.1 0.5 0.3 0.2\n"       # 越界，裁剪后仍合法 → 保留
        "9 0.5 0.5 0.1 0.1\n"       # 类别越界 → 丢弃
        "0 0.5 0.5 0.0 0.2\n"       # 退化框 → 丢弃
        "bad line\n"
        "inf 0.5 0.5 0.2 0.2\n"
        "1.5 0.7 0.7 0.2 0.2\n"
        "0 0.5 0.5 0.2 0.2\n",      # 重复框 → 丢弃
        encoding="utf-8",
    )
    detections = parse_label_file(path)
    assert len(detections) == 3
    clipped = detections[2]
    assert clipped.class_id == 2
    assert clipped.bbox[2] == pytest.approx(1.0)


def test_manifest_roundtrip_and_filtering(tmp_path: Path):
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"subset": "train_local", "split": "train", "source_group": "video:a",
         "frame_key": "a-0", "image": str(tmp_path / "0.jpg"), "label": str(tmp_path / "0.txt")},
        {"subset": "train_local", "split": "train", "source_group": "video:a",
         "frame_key": "a-1", "image": str(tmp_path / "1.jpg"), "label": str(tmp_path / "1.txt")},
        {"subset": "external", "split": "test", "source_group": "video:b",
         "frame_key": "b-0", "image": str(tmp_path / "x.jpg"), "label": str(tmp_path / "x.txt")},
    ]
    manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert len(read_manifest(manifest)) == 2
    assert len(read_manifest(manifest, subsets={"external"})) == 1

    # 只有一张标签可用；空标签帧与静态帧被跳过
    (tmp_path / "0.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (tmp_path / "1.txt").write_text("\n", encoding="utf-8")
    frames = load_annotated_frames(manifest)
    assert len(frames) == 1
    assert frames[0].frame_key == "a-0"
    assert frames[0].frame_index == 0
    assert frames[0].detections[0].class_id == 1


def test_manifest_rejects_video_export_aliases_in_different_splits(tmp_path: Path):
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"subset": f"{split}_local", "split": split, "source_group": f"video:{name}",
         "frame_key": f"{name}-5", "image": str(tmp_path / f"{name}.jpg"),
         "label": str(tmp_path / f"{name}.txt")}
        for split, name in (("train", "drowning55_mp4_mp4"), ("test", "drowning55_mp4"))
    ]
    manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="video:drowning55.*crosses splits"):
        load_annotated_frames(manifest)
