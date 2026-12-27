"""脚手架自检：模块可导入与配置契约可加载；实现类断言已随各 Task 转正。"""
from __future__ import annotations

import importlib

import pytest

STUB_MODULES = [
    "drone_rescue.config",
    "drone_rescue.calibration",
    "drone_rescue.alerts",
    "drone_rescue.pipeline",
    "drone_rescue.tracking.geometry",
    "drone_rescue.tracking.association",
    "drone_rescue.tracking.tracker",
    "drone_rescue.tracking.tracklets",
    "drone_rescue.temporal.windows",
    "drone_rescue.temporal.kinematics",
    "drone_rescue.temporal.features",
    "drone_rescue.temporal.tcn",
    "drone_rescue.temporal.losses",
    "drone_rescue.training.train",
    "drone_rescue.evaluation.bootstrap",
]


# torch 模块（定义 nn.Module 子类 / 消费 torch 张量）顶层 import torch，
# 无 torch 环境下跳过而不是失败。
TORCH_MODULES = {"drone_rescue.temporal.tcn", "drone_rescue.training.train"}


@pytest.mark.parametrize("modname", STUB_MODULES)
def test_stub_module_imports(modname):
    if modname in TORCH_MODULES:
        pytest.importorskip("torch")
    importlib.import_module(modname)


def test_windows_minimal_smoke():
    """windows 实现落地后的最小冒烟（原 NotImplementedError 断言随实现移除）。"""
    from pathlib import Path

    from drone_rescue.temporal.windows import FrameSample, Tracklet, make_windows

    samples = [
        FrameSample(
            frame_key=f"f{i}", image_path=Path("x.jpg"),
            bbox=(0.1, 0.4, 0.2, 0.6), frame_index=i, class_id=0,
        )
        for i in range(4)
    ]
    track = Tracklet(track_id="t0", source_group="g", split="train", class_id=0, samples=samples)
    windows = make_windows(track)
    assert len(windows) == 1 and windows[0].length == 4


def test_pipeline_config_contract():
    from drone_rescue.config import PipelineConfig

    cfg = PipelineConfig()
    assert cfg.detection_mode in pipeline_modes()
    # Task 12 契约：CLI 字段名保留 min_consecutive；积分语义在 min_credit
    assert hasattr(cfg, "min_consecutive")
    assert cfg.min_credit > 0
    assert cfg.credit_decay_per_frame > 0
    # Task 13 契约：发射起点 min_length
    assert cfg.min_length >= 1
    # Task 10/14 契约：YOLO 温度独立文件
    assert cfg.yolo_temperature_path.endswith("yolo_calibration.json")


def pipeline_modes():
    from drone_rescue.pipeline import DETECTION_MODES

    return DETECTION_MODES


def test_project_paths_layout():
    from drone_rescue.config import ProjectPaths

    paths = ProjectPaths.from_root(".")
    assert paths.manifests.parent.name == "data"
    assert paths.tcn_data.parent.name == "data"
