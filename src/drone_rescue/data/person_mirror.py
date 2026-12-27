"""Task 17：Person 单类标签镜像（硬链接图片 + 类别折叠为 0）。

必须在 canonical 重建之后重跑：镜像与原 canonical 共享图片 inode，标签是独立文件。
"""
from __future__ import annotations

import os
from pathlib import Path

from drone_rescue.data.manifest import parse_label_file

DEFAULT_SUBSETS = ("train_local", "val_local", "test_local")
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _image_for(label_path: Path, images_dir: Path) -> Path | None:
    for suffix in _IMAGE_SUFFIXES:
        candidate = images_dir / f"{label_path.stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _hardlink(source: Path, target: Path) -> str:
    if target.exists():
        if os.path.samefile(source, target):
            return "existing"
        target.unlink()
    os.link(source, target)
    return "linked"


def _person_label_lines(path: Path) -> list[str]:
    lines = []
    for detection in parse_label_file(path):
        x1, y1, x2, y2 = detection.bbox
        lines.append(
            f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
            f"{x2 - x1:.6f} {y2 - y1:.6f}"
        )
    return lines


def build_person_mirror(
    canonical_root: Path,
    out_root: Path,
    subsets=DEFAULT_SUBSETS,
) -> dict:
    canonical_root = Path(canonical_root)
    out_root = Path(out_root)
    if not canonical_root.exists():
        raise ValueError(f"canonical root not found: {canonical_root}")
    summary = {
        "canonical_root": str(canonical_root),
        "out_root": str(out_root),
        "subsets": list(subsets),
        "labels_written": 0,
        "images_linked": 0,
        "images_existing": 0,
        "missing_images": 0,
        "empty_labels": 0,
    }
    for subset in subsets:
        labels_dir = canonical_root / "labels" / subset
        images_dir = canonical_root / "images" / subset
        if not labels_dir.exists():
            continue
        out_labels = out_root / "labels" / subset
        out_images = out_root / "images" / subset
        out_labels.mkdir(parents=True, exist_ok=True)
        out_images.mkdir(parents=True, exist_ok=True)
        for label_path in sorted(labels_dir.glob("*.txt")):
            image_path = _image_for(label_path, images_dir)
            if image_path is None:
                summary["missing_images"] += 1
                continue
            lines = _person_label_lines(label_path)
            (out_labels / label_path.name).write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            summary["labels_written"] += 1
            if not lines:
                summary["empty_labels"] += 1
            status = _hardlink(image_path, out_images / image_path.name)
            summary["images_linked" if status == "linked" else "images_existing"] += 1
    return summary
