"""公共 fixture：合成检测/轨迹，供骨架自检与后续实现测试复用。"""
from __future__ import annotations

import pytest


@pytest.fixture
def synthetic_detections():
    """三帧合成检测（同一条轨迹的小位移 + 一帧类别变化 + 一帧缺席）。"""
    return [
        {"frame": 0, "box": (10.0, 10.0, 30.0, 40.0), "cls": 0, "conf": 0.9},
        {"frame": 1, "box": (11.0, 10.0, 31.0, 40.0), "cls": 1, "conf": 0.8},
        # 帧 2 缺席：计龄/gap 语义的测试点
        {"frame": 3, "box": (12.0, 10.0, 32.0, 40.0), "cls": 0, "conf": 0.7},
    ]


@pytest.fixture
def synthetic_tracklets(synthetic_detections):
    """单条轨迹的 tracklet 视图（与 windows/temporal 层的键约定对齐）。"""
    return [
        {
            "track_id": 0,
            "boxes": [d["box"] for d in synthetic_detections],
            "frame_indices": [d["frame"] for d in synthetic_detections],
            "classes": [d["cls"] for d in synthetic_detections],
        }
    ]


@pytest.fixture
def seadronessee_mirror():
    """在 tmp_path 下写出 SeaDronesSee 镜像的最小目录树。"""
    import yaml as _yaml

    def write(root, indices, *, classes=(0,), shard="shard_000"):
        images = root / "data" / "images" / "train" / shard
        labels = root / "data" / "labels" / "train" / shard
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        (root / "data" / "data.yaml").write_text(
            _yaml.safe_dump({"nc": 5, "names": {
                0: "swimmer", 1: "boat", 2: "jetski",
                3: "life_saving_appliances", 4: "buoy"}}, sort_keys=False),
            encoding="utf-8",
        )
        for index in indices:
            (images / f"{index}.jpg").write_bytes(b"\xff\xd8fake")
            rows = [f"{cls} 0.30 0.40 0.10 0.20" for cls in classes]
            (labels / f"{index}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        return root

    return write
