"""Task 4：真实长度窗口 + 掩码（已实现，与原仓库 make_windows 同口径）。

锁定要点：
- 窗口长度 = 轨迹真实长度 + 等长 mask，无 linspace/复制填充；
- 溺水标签 = 窗口内任意帧含溺水（spec §5.3）；
- 长轨迹滑窗：starts = range(0, total-window+1, stride) 且补末对齐窗口；
- C-6：class_id 越界（含 -1 哨兵）抛 ValueError 且信息含 track 与 frame_key；
- 运动学整轨预算一次再切片：中段窗口首行不得被置零（防缺陷 2 从运动学通道复发）；
- to_manifest 顶层键面锁定，kinematics 挂在每个 sample 内部。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from drone_rescue.temporal.kinematics import KINEMATICS_DIM, KINEMATICS_NAMES
from drone_rescue.temporal.windows import (
    FrameSample,
    Tracklet,
    TemporalWindow,
    make_windows,
)


def _track(classes, start_frame=0, step=1):
    """构造匀速右移的归一化坐标轨迹（x = 0.1 + 0.01*i）。"""
    samples = [
        FrameSample(
            frame_key=f"f{start_frame + i}",
            image_path=Path("img.jpg"),
            bbox=(0.1 + 0.01 * i, 0.4, 0.2 + 0.01 * i, 0.6),
            frame_index=start_frame + i,
            class_id=cls,
        )
        for i, cls in enumerate(classes)
    ]
    return Tracklet(
        track_id="t0", source_group="grp", split="train", class_id=classes[-1], samples=samples
    )


def test_windows_have_real_length_and_mask():
    """短轨迹保留真实长度（4 帧 → 1 窗口 length=4），mask 前 4 位有效。"""
    windows = make_windows(_track([0, 0, 0, 0]))
    assert len(windows) == 1
    w = windows[0]
    assert w.length == 4 and w.window == 16
    assert w.mask == [True] * 4 + [False] * 12
    assert [s.frame_key for s in w.samples] == ["f0", "f1", "f2", "f3"]  # 原始帧，无复制填充


def test_drowning_label_any_frame_semantics():
    """窗口内任意帧含溺水 → 标签 1；全非溺水（含岸上人 2）→ 0。"""
    assert make_windows(_track([0, 0, 1, 0]))[0].label == 1
    assert make_windows(_track([1, 0, 0, 0]))[0].label == 1
    assert make_windows(_track([0, 0, 2, 0]))[0].label == 0
    assert make_windows(_track([0, 0, 0, 0]))[0].label == 0


def test_no_fake_padding_duplicates():
    """20 帧轨迹 window16/stride8 → 2 个窗口（starts 0 与 4），无伪填充重复。"""
    windows = make_windows(_track([0] * 20))
    assert [w.length for w in windows] == [16, 16]
    assert [w.samples[0].frame_index for w in windows] == [0, 4]
    # 两窗口共享 12 帧但是不同窗口对象（不是同一窗口的重复）
    assert windows[0].samples[0] is not windows[1].samples[0]


def test_invalid_label_raises_with_track_and_frame_key():
    """C-6：越界/哨兵类别抛错且信息含 track 与 frame_key，不得静默折叠。"""
    with pytest.raises(ValueError, match="t0"):
        make_windows(_track([0, -1, 0, 0]))
    with pytest.raises(ValueError, match="f1"):
        make_windows(_track([0, 5, 0, 0]))
    # Tracklet.class_id 的校验在 binary_label 属性上（惰性，与原仓库一致）
    with pytest.raises(ValueError, match="track t0"):
        _track([-1]).binary_label


def test_sample_kinematics_precomputed_whole_track():
    """运动学整轨预算：中段窗口的首行差分来自全局前一帧，不得被置零。"""
    windows = make_windows(_track([0] * 20, start_frame=40))
    second = windows[1]  # 起始于全局 index 4（frame_index 44）
    dx = second.sample_kinematics[0][KINEMATICS_NAMES.index("dx")]
    gap = second.sample_kinematics[0][KINEMATICS_NAMES.index("frame_gap")]
    assert dx == pytest.approx(0.01)  # 逐窗口重算会得到 0
    assert gap == pytest.approx(1.0)
    for w in windows:
        assert len(w.sample_kinematics) == w.length
        assert all(len(row) == KINEMATICS_DIM for row in w.sample_kinematics)


def test_to_manifest_locked_keys():
    """to_manifest 顶层键面锁定；kinematics 挂在 sample 内部同进同退。"""
    manifest = make_windows(_track([0, 1, 0, 0]))[0].to_manifest()
    assert set(manifest) == {
        "track_id", "group", "split", "label", "length", "window", "sample_labels", "samples",
    }
    assert manifest["label"] == 1
    assert manifest["sample_labels"] == [0, 1, 0, 0]
    assert all("kinematics" in s and len(s["kinematics"]) == KINEMATICS_DIM for s in manifest["samples"])


def test_window_invariants_enforced():
    """TemporalWindow 不变式：length/samples/labels/kinematics 错位即抛。"""
    samples = [
        FrameSample("f0", Path("i.jpg"), (0.1, 0.4, 0.2, 0.6), 0, 0),
        FrameSample("f1", Path("i.jpg"), (0.11, 0.4, 0.21, 0.6), 1, 0),
    ]
    base = dict(track_id="t", source_group="g", split="s", label=0, window=16)
    with pytest.raises(ValueError):
        TemporalWindow(**base, samples=samples, length=3, sample_labels=[0, 0])
    with pytest.raises(ValueError):
        TemporalWindow(**base, samples=samples, length=2, sample_labels=[0])
    with pytest.raises(ValueError):
        TemporalWindow(**base, samples=samples, length=2, sample_labels=[0, 0], sample_kinematics=[[0.0] * 8])
    ok = TemporalWindow(
        **base, samples=samples, length=2, sample_labels=[0, 0],
        sample_kinematics=[[0.0] * KINEMATICS_DIM, [0.0] * KINEMATICS_DIM],
    )
    assert ok.mask == [True, True] + [False] * 14
