"""SeaDronesSee 镜像帧 → AnnotatedFrame。

镜像把多段视频压平成一个全局帧号序列且未保留视频归属，因此"帧号连续"是重建
序列的唯一依据：`split_frame_runs` 用间隔切段，段内才允许被跟踪器连成一条轨迹。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from drone_rescue.config import NUM_CLASSES
from drone_rescue.data.manifest import parse_label_file
from drone_rescue.data.seadronessee_source import ALLOWED_LICENSES, IMAGE_SUFFIXES
from drone_rescue.tracking.tracklets import AnnotatedFrame

SWIMMER_NAME = "swimmer"
_INT_STEM = re.compile(r"^\d+$")


def read_swimmer_class(data_yaml: Path) -> int:
    config = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    names = config.get("names") or {}
    items = list(names.items() if isinstance(names, dict) else enumerate(names))
    swimmer_class = None
    for class_id, name in items:
        if str(name).strip().lower() == SWIMMER_NAME:
            swimmer_class = int(class_id)
            break
    if swimmer_class is None:
        raise ValueError(f"'{SWIMMER_NAME}' class not found in {data_yaml}: {names}")
    # 类表边界（spec §4 的 nc==5 契约 + REQUIREMENTS C-6 同族 bug）：swimmer 落在
    # 0..NUM_CLASSES-1 之外时，parse_label_file(num_classes=NUM_CLASSES) 会静默丢掉每一个
    # swimmer 框，用户只会收到误导性的 "no swimmer frames"，而非类表漂移错误。
    if not 0 <= swimmer_class < NUM_CLASSES:
        raise ValueError(
            f"'{SWIMMER_NAME}' resolves to class id {swimmer_class}, outside the project "
            f"num_classes={NUM_CLASSES} range: parse_label_file would silently drop every "
            f"swimmer box. Check the mirror class table: {data_yaml}: {names}"
        )
    # 声明的 nc 与类表长度必须一致：截断/膨胀的类表意味着下游写死的 id 映射不再成立。
    nc = config.get("nc")
    if nc is not None and int(nc) != len(items):
        raise ValueError(
            f"class table length {len(items)} disagrees with declared nc={nc} in "
            f"{data_yaml}: {names}"
        )
    return swimmer_class


def require_license_record(licenses_path: Path, name_contains: str) -> dict:
    path = Path(licenses_path)
    if not path.exists():
        raise ValueError(f"missing license registry: {path}")
    matched: dict | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if name_contains.lower() in str(record.get("name", "")).lower():
            matched = record  # 追加式登记簿：最后一条匹配 = 最新，早先坏行不能盖住新行
    if matched is None:
        raise ValueError(f"no license record for {name_contains!r} in {path}")
    # 存在性放行只是装饰：与下载侧 check_license 同源，真校验许可与用途。
    license_id = str(matched.get("license", ""))
    if license_id not in ALLOWED_LICENSES:
        raise ValueError(
            f"license record for {name_contains!r} has license={license_id!r} "
            f"not in {sorted(ALLOWED_LICENSES)}: {path}"
        )
    if not str(matched.get("allowed_use", "")).strip():
        raise ValueError(
            f"license record for {name_contains!r} is missing 'allowed_use': {path}"
        )
    return matched


def split_frame_runs(indices: list[int], max_gap: int = 2) -> list[list[int]]:
    ordered = sorted(set(int(index) for index in indices))
    runs: list[list[int]] = []
    current: list[int] = []
    for index in ordered:
        if current and index - current[-1] > max_gap:
            runs.append(current)
            current = []
        current.append(index)
    if current:
        runs.append(current)
    return runs


def load_seadronessee_frames(
    source_root: Path,
    *,
    shard: str = "shard_000",
    split: str = "train",
    max_gap: int = 2,
    min_run: int = 4,
    swimmer_class: int | None = None,
) -> list[AnnotatedFrame]:
    if split != "train":
        raise ValueError(
            f"load_seadronessee_frames only accepts split='train', got {split!r}: "
            "镜像自带的 val 一律不导入，选到 val 目录却仍打上 split='train' 会把验证集"
            "混进训练池"
        )
    root = Path(source_root)
    images_dir = root / "data" / "images" / split / shard
    labels_dir = root / "data" / "labels" / split / shard
    if not images_dir.is_dir():
        raise FileNotFoundError(f"no image dir: {images_dir}")
    if swimmer_class is None:
        swimmer_class = read_swimmer_class(root / "data" / "data.yaml")

    by_index: dict[int, Path] = {}
    for path in images_dir.iterdir():
        if path.suffix.lower() in IMAGE_SUFFIXES and _INT_STEM.match(path.stem):
            by_index[int(path.stem)] = path
    if not by_index:
        return []

    frames: list[AnnotatedFrame] = []
    for run_id, indices in enumerate(split_frame_runs(list(by_index), max_gap=max_gap)):
        if len(indices) < min_run:
            continue
        group = f"sd:{shard}:run{run_id:03d}"
        for index in indices:
            image_path = by_index[index]
            detections = [
                detection for detection in parse_label_file(labels_dir / f"{index}.txt")
                if detection.class_id == swimmer_class
            ]
            if not detections:
                continue
            frames.append(
                AnnotatedFrame(
                    frame_key=f"{shard}-{index}",
                    source_group=group,
                    split="train",
                    frame_index=index,
                    image_path=image_path,
                    detections=detections,
                )
            )
    return frames
