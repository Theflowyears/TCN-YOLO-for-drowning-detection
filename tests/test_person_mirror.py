"""Task 17：Person 单类镜像（硬链接、类别折叠、幂等）。"""
from __future__ import annotations

import os
from pathlib import Path

from drone_rescue.data.person_mirror import build_person_mirror


def test_person_mirror_folds_classes_and_hardlinks(tmp_path: Path):
    canonical = tmp_path / "canonical"
    (canonical / "images" / "train_local").mkdir(parents=True)
    (canonical / "labels" / "train_local").mkdir(parents=True)
    image = canonical / "images" / "train_local" / "a.jpg"
    image.write_bytes(b"fake-jpeg-bytes")
    (canonical / "labels" / "train_local" / "a.txt").write_text(
        "2 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8"
    )

    out = tmp_path / "canonical_person"
    summary = build_person_mirror(canonical, out)
    assert summary["labels_written"] == 1
    assert summary["images_linked"] == 1
    mirrored = out / "labels" / "train_local" / "a.txt"
    lines = mirrored.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(line.startswith("0 ") for line in lines)
    assert os.path.samefile(image, out / "images" / "train_local" / "a.jpg")

    again = build_person_mirror(canonical, out)
    assert again["images_existing"] == 1
    assert again["labels_written"] == 1


def test_missing_image_is_counted_not_fatal(tmp_path: Path):
    canonical = tmp_path / "canonical"
    (canonical / "labels" / "train_local").mkdir(parents=True)
    (canonical / "labels" / "train_local" / "orphan.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    summary = build_person_mirror(canonical, tmp_path / "out")
    assert summary["missing_images"] == 1
    assert summary["labels_written"] == 0
