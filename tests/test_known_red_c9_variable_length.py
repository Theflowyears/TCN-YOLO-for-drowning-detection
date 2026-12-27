"""C-9 变长堆叠回归锁 —— 已转绿（⑤ features.py 落地，2026-10-27 凌晨）。

历史：原仓库 temporal/features.py:238 的 torch.stack 在变长窗口上抛
RuntimeError（[16,1280] vs [10,1280]）且无测试覆盖，「52 passed」是假象安全
（resume-notes §2.1 / REQUIREMENTS C-9，qoder 步骤 3/14/15 三次强调）。本测试
曾以 known_red 标记保持**故意红色**；rewrite 的 features.build_payload 变长
安全组装落地后转绿，known_red 标记已删除，现为常规回归锁。

基线读法：全绿（数字见 coop/OVERNIGHT-REPORT.md 终稿）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from drone_rescue.temporal.features import build_payload
from drone_rescue.temporal.windows import FrameSample, Tracklet, make_windows


def _track(n: int, track_id: str = "t0") -> Tracklet:
    samples = [
        FrameSample(
            frame_key=f"{track_id}-f{40 + i}",
            image_path=Path("img.jpg"),
            bbox=(0.1 + 0.01 * i, 0.4, 0.2 + 0.01 * i, 0.6),
            frame_index=40 + i,
            class_id=0,
        )
        for i in range(n)
    ]
    return Tracklet(track_id=track_id, source_group="grp", split="train", class_id=0, samples=samples)


def test_variable_length_payload_assembles_without_stack_error():
    """混合长度 [16, 10] 组装：不抛 stack 尺寸错、长度守恒、零向量填充为 0。"""
    payload = build_payload([*make_windows(_track(16)), *make_windows(_track(10, "t1"))])
    assert set(payload) >= {"features", "mask", "frame_y", "lengths"}
    assert list(payload["lengths"]) == [16, 10]
    features = payload["features"]
    assert features.shape == (26, 8), "变长安全组装应按 lengths 紧凑拼接，行数 = Σlengths"
    assert features.dtype == np.float32
    assert all(bool(row.any()) for row in features), (
        "不得出现零向量填充（原 features.py:227，训练/推理分布差来源）"
    )
