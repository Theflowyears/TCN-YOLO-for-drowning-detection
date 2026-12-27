"""canonical manifest → 带检测的标注帧。

只做数据入口该做的事：解析、裁剪到 [0,1]、拒绝非法标签；不读图片、不建轨迹。
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from drone_rescue.config import NUM_CLASSES
from drone_rescue.tracking.geometry import Detection

LOCAL_SUBSETS = {"train_local", "val_local", "test_local"}
_MIN_BOX = 1e-5
_VIDEO_FRAME = re.compile(r"^(?P<prefix>.+)-(?P<frame>\d+)$")
_VIDEO_SUFFIX = re.compile(r"(?:[._-](?:mp4|mov|avi|mkv|webm))+$", re.IGNORECASE)


@dataclass(frozen=True)
class ManifestRow:
    subset: str
    split: str
    source_group: str
    frame_key: str
    image: Path
    label: Path


def parse_video_frame(frame_key: str) -> tuple[str, int] | None:
    """``video-123`` → (``video``, 123)；静态图族返回 None（不做时序重建）。"""
    match = _VIDEO_FRAME.match(frame_key)
    if not match:
        return None
    return match.group("prefix"), int(match.group("frame"))


def source_group_identity(group: str) -> str:
    """Normalize export suffixes when comparing video groups across splits."""
    if isinstance(group, str) and group.startswith("video:"):
        alias = _VIDEO_SUFFIX.sub("", group).rstrip("_-")
        if len(alias) > len("video:"):
            return alias.casefold()
    return group


def parse_label_file(path: Path, num_classes: int = NUM_CLASSES) -> list[Detection]:
    """解析 YOLO 标签；越界类别 / 非有限值 / 退化框 / 重复框一律丢弃。"""
    if not path.exists():
        return []
    detections: list[Detection] = []
    seen: set[tuple] = set()
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        try:
            class_value = float(parts[0])
            xc, yc, width, height = (float(value) for value in parts[1:5])
        except ValueError:
            continue
        if not class_value.is_integer() or not 0 <= class_value < num_classes:
            continue
        class_id = int(class_value)
        if not all(math.isfinite(value) for value in (xc, yc, width, height)):
            continue
        if width <= _MIN_BOX or height <= _MIN_BOX:
            continue
        x1, y1 = xc - width / 2, yc - height / 2
        x2, y2 = xc + width / 2, yc + height / 2
        x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
        x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
        if x2 - x1 <= _MIN_BOX or y2 - y1 <= _MIN_BOX:
            continue
        key = (class_id, round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5))
        if key in seen:
            continue
        seen.add(key)
        detections.append(Detection(class_id, (x1, y1, x2, y2)))
    return detections


def read_manifest(path: Path, subsets: set[str] | None = None) -> list[ManifestRow]:
    subsets = LOCAL_SUBSETS if subsets is None else subsets
    rows: list[ManifestRow] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if payload.get("subset") not in subsets:
                continue
            rows.append(
                ManifestRow(
                    subset=payload["subset"],
                    split=payload["split"],
                    source_group=payload["source_group"],
                    frame_key=payload["frame_key"],
                    image=Path(payload["image"]),
                    label=Path(payload["label"]),
                )
            )
    return rows


def load_annotated_frames(path: Path, subsets: set[str] | None = None):
    """读 manifest → AnnotatedFrame；静态帧与空标签帧被跳过。"""
    from drone_rescue.tracking.tracklets import AnnotatedFrame

    frames = []
    splits = {}
    for row in read_manifest(path, subsets):
        parsed = parse_video_frame(row.frame_key)
        if parsed is None:
            continue
        identity = source_group_identity(row.source_group)
        if splits.setdefault(identity, row.split) != row.split:
            raise ValueError(f"video source group {identity!r} crosses splits in {path}")
        detections = parse_label_file(row.label)
        if not detections:
            continue
        frames.append(
            AnnotatedFrame(
                frame_key=row.frame_key,
                source_group=row.source_group,
                split=row.split,
                frame_index=parsed[1],
                image_path=row.image,
                detections=detections,
            )
        )
    return frames
