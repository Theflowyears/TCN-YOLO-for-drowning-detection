"""Task 6：payload 组装（已实现；C-9 全部要点落地）。

锁定要点：
- payload 键 ⊇ features/mask/frame_y/lengths（与 training.train.REQUIRED_PAYLOAD_KEYS 对齐）；
- 变长安全：混合长度窗口组装不抛 stack 尺寸错，dtype 统一 float32；
- 零向量填充禁止：全零有效行 → ValueError；正常数据无全零行；
- frame_y 与 features 行一一对应（长度 = Σlengths）；mask 形状 (n, window)；
- 静态守卫：features.py 不得调用 kinematics()（只能消费预计算行）；
- 外观特征（可选）拼接在运动学之前：D = appearance_dim + 8。
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from drone_rescue.temporal.features import build_payload
from drone_rescue.temporal.windows import FrameSample, Tracklet, make_windows

FEATURES_SRC = (
    Path(__file__).resolve().parents[1] / "src" / "drone_rescue" / "temporal" / "features.py"
)


def _track(n, track_id="t0", start_frame=40, drowning_at=None):
    samples = [
        FrameSample(
            frame_key=f"{track_id}-f{start_frame + i}",
            image_path=Path("img.jpg"),
            bbox=(0.1 + 0.01 * i, 0.4, 0.2 + 0.01 * i, 0.6),
            frame_index=start_frame + i,
            class_id=1 if (drowning_at is not None and i == drowning_at) else 0,
        )
        for i in range(n)
    ]
    return Tracklet(
        track_id=track_id, source_group="grp", split="train", class_id=0, samples=samples
    )


def test_payload_keys_contract():
    """payload 键 ⊇ features/mask/frame_y/lengths；lengths 与窗口真实长度一致。"""
    payload = build_payload([*make_windows(_track(16)), *make_windows(_track(10, "t1", drowning_at=3))])
    assert set(payload) >= {"features", "mask", "frame_y", "lengths"}
    assert list(payload["lengths"]) == [16, 10]
    assert list(payload["labels"]) == [0, 1]  # any-frame 标签随窗口
    assert payload["track_ids"] == ["t0", "t1"]


def test_variable_length_stack_regression():
    """混合长度 [16,10,4] 组装：不抛 stack 尺寸错；行数守恒；dtype 统一 float32。"""
    payload = build_payload(
        [*make_windows(_track(16)), *make_windows(_track(10, "t1")), *make_windows(_track(4, "t2"))]
    )
    assert list(payload["lengths"]) == [16, 10, 4]
    assert payload["features"].shape == (30, 8)
    assert payload["features"].dtype == np.float32
    assert payload["frame_y"].shape == (30,)
    assert payload["mask"].shape == (3, 16)
    # 短窗口的 mask 后缀必须无效
    assert list(payload["mask"][2]) == [True] * 4 + [False] * 12


def test_no_zero_vector_padding():
    """C-9：全零有效行 → ValueError（含 track/frame_key）；正常数据无全零行。"""
    payload = build_payload([*make_windows(_track(16)), *make_windows(_track(10, "t1"))])
    rows = payload["features"]
    assert all(bool(r.any()) for r in rows)

    zero_app = {f"t0-f{40+i}": [0.0] * 4 for i in range(16)}
    zero_app.update({f"t1-f{40+i}": [0.0] * 4 for i in range(10)})
    with pytest.raises(ValueError, match="zero appearance"):
        build_payload([*make_windows(_track(16)), *make_windows(_track(10, "t1"))], appearance=zero_app)


def test_frame_y_aligned_with_features():
    """frame_y 逐行对齐 features（长度 = Σlengths），且与 sample_labels 一致。"""
    payload = build_payload(make_windows(_track(6, drowning_at=2)))
    assert payload["frame_y"].tolist() == [0, 0, 1, 0, 0, 0]
    assert payload["frame_y"].shape[0] == payload["features"].shape[0] == 6


def test_kinematics_not_recomputed_static():
    """静态守卫：features.py 不得调用 kinematics()（只能消费 window.sample_kinematics）。"""
    tree = ast.parse(FEATURES_SRC.read_text(encoding="utf-8"))
    offenders = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "kinematics")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "kinematics")
        )
    ]
    assert not offenders, f"features.py 禁止逐样本调用 kinematics(): {offenders}"


def test_appearance_concatenation():
    """提供外观特征时：行 = [外观 ++ 运动学]，D = dim_app + 8；维度不一致报错。"""
    windows = [*make_windows(_track(16)), *make_windows(_track(10, "t1"))]
    app = {}
    for w in windows:
        for s in w.samples:
            app[s.frame_key] = [0.5] * 4
    payload = build_payload(windows, appearance=app)
    assert payload["features"].shape == (26, 12)
    assert payload["feature_dim"] == 12
    # 前 4 列是外观，后 8 列是运动学
    assert (payload["features"][0][:4] == np.float32(0.5)).all()
    assert payload["features"][0][4:].shape == (8,)

    bad = {k: v for k, v in app.items()}
    first_key = next(iter(bad))
    bad[first_key] = [0.5] * 3
    with pytest.raises(ValueError, match="inconsistent"):
        build_payload(windows, appearance=bad)
