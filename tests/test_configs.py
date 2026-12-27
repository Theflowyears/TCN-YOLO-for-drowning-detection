"""Task 18/19：配置契约。

现在就生效的守卫：
- yolo_hyp_person.yaml 与 yolo_hyp.yaml 的差异键**恰为** {mosaic, scale, translate}；
- yolo11s_p2.yaml 的 Detect 层输入恰 4 个（nl==4 的静态形态）。
ultralytics 环境下另验构建期守卫（Task 18）：stride==[4,8,16,32] 且 nl==4。
"""
from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _load(name: str) -> dict:
    with (CONFIGS / name).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _detect_row(model_cfg: dict) -> list:
    for layer in model_cfg["head"]:
        if layer[2] == "Detect":
            return layer
    raise AssertionError("head 缺少 Detect 层")


def test_person_hyp_differs_only_in_three_keys():
    """Task 19 契约：与 yolo_hyp.yaml 只差 mosaic/scale/translate。"""
    base = _load("yolo_hyp.yaml")
    person = _load("yolo_hyp_person.yaml")
    assert set(base) == set(person), "键集合必须一致（只允许值不同）"
    diff = {k for k in base if base[k] != person[k]}
    assert diff == {"mosaic", "scale", "translate"}, f"差异键越界: {diff}"


def test_yolo11s_p2_detect_has_four_inputs():
    """Task 18 静态形态：Detect 收 P2/P3/P4/P5 四层。"""
    cfg = _load("yolo11s_p2.yaml")
    row = _detect_row(cfg)
    assert len(row[0]) == 4


def test_yolo11s_p2_scale_s_is_default_for_filename():
    """文件名 yolo11s_p2 → scales 里必须含 s 档（ultralytics 按文件名猜 scale）。"""
    cfg = _load("yolo11s_p2.yaml")
    assert "s" in cfg.get("scales", {})


def test_pipeline_yaml_matches_dataclass_defaults():
    """Task 12-14：配置模板与 PipelineConfig 默认值不得分叉。"""
    from drone_rescue.config import PipelineConfig

    payload = _load("pipeline.yaml")
    defaults = PipelineConfig()
    for key in (
        "min_consecutive", "min_credit", "credit_decay_per_frame",
        "min_length", "cooldown", "threshold", "detection_mode",
    ):
        assert payload[key] == getattr(defaults, key), key
    assert payload["fusion"]["w"] == defaults.fusion_w
    assert defaults.reset_below == 0.4


def test_yolo11s_p2_stride_and_nl():
    """Task 18 构建期守卫：stride==[4,8,16,32] 且 nl==4（需 ultralytics+torch）。"""
    ultralytics = pytest.importorskip("ultralytics")
    pytest.importorskip("torch")
    model = ultralytics.YOLO(str(CONFIGS / "yolo11s_p2.yaml"))
    assert [int(s) for s in model.model.stride] == [4, 8, 16, 32]
    assert model.model.model[-1].nl == 4
