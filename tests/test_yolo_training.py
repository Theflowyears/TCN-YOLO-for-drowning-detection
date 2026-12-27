"""YOLO 训练/评估封装的指标提取（不跑 GPU）。"""
from __future__ import annotations

import sys
from types import SimpleNamespace

from drone_rescue.training.yolo import _metric_dict, train_yolo


class _Box:
    ap_class_index = [0, 2]
    maps = [0.5, 0.4]
    p = [0.8, 0.6]
    r = [0.7, 0.5]
    mp = 0.7
    mr = 0.6
    map50 = 0.55
    map = 0.45


class _Result:
    results_dict = {"metrics/mAP50(B)": 0.55, "metrics/mAP50-95(B)": 0.45}
    names = {0: "Person", 2: "Drowning"}
    box = _Box()
    speed = {"inference": 12.5, "preprocess": 1.5}


def test_metric_dict_extracts_per_class_and_speed():
    payload = _metric_dict(_Result())
    assert payload["metrics"]["box_map50"] == 0.55
    assert payload["per_class"]["0"]["name"] == "Person"
    assert payload["per_class"]["2"]["mAP50-95"] == 0.4
    assert payload["speed_ms"]["inference"] == 12.5


def test_resume_passes_the_explicit_checkpoint_and_worker_override(tmp_path, monkeypatch):
    checkpoint = tmp_path / "last.pt"
    checkpoint.touch()
    captured = {}

    class FakeYolo:
        def __init__(self, weights):
            captured["weights"] = weights
            self.trainer = SimpleNamespace(save_dir=tmp_path)

        def train(self, **options):
            captured.update(options)

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYolo))
    train_yolo(checkpoint, "data.yaml", "hyp.yaml", tmp_path, "test", workers=0, resume=True)
    assert captured["weights"] == str(checkpoint)
    assert captured["resume"] is True
    assert captured["workers"] == 0
