"""特征 payload 组装（Task 6，C-9 契约）—— 变长安全，known_red 已转绿。

payload 契约键（与 training.train.REQUIRED_PAYLOAD_KEYS 对齐）：
- ``features``: (Σlengths, D) float32 紧凑存储（D = appearance_dim + KINEMATICS_DIM；
  原契约 D=1280+8=1288 由 build_tcn_data 提供外观特征时自然形成；无外观时 D=8）；
- ``mask``: (n, window) bool，第 i 行前 lengths[i] 位有效；
- ``frame_y``: (Σlengths,) int 逐帧标签（只在有效位定义，与 features 行一一对应）；
- ``lengths``: (n,) int；另附 ``labels``（窗口级 any-frame 标签）与 ``track_ids``。

回归锁（C-9，全部落地）：
- **变长安全**：紧凑存储 + lengths，不存在统一长度堆叠 —— 原 features.py:238 的
  ``torch.stack`` 尺寸冲突死路径（[16,1280] vs [10,1280]）在本结构下无处发生；
- **零向量填充禁止**（原 features.py:227）：外观部分全零（读图失败的痕迹）→
  ValueError；整行全零同样禁止。零向量进数据集是训练/推理分布差的来源之一；
- **运动学消费预计算值** ``window.sample_kinematics[i]``（整条轨迹预算一次，见
  windows.py）；本模块**不调用** ``kinematics()``（tests/test_features.py 有
  AST 静态守卫，qoder 步骤14 陷阱：逐窗口重算会把每窗口首帧差分置零）；
- **dtype 统一 fp32**（C-9 补充：原实现存 fp16、推理 fp32 的口径分裂）；
- batch 训练时的补位由训练侧负责（按 lengths 分桶/补位），补位不进损失与池化
  （mask 已随 payload 下发）；
- ``_index_map`` 的 O(样本²) 实测 0.08s@734帧 —— 不敏感，**不要**再优化。
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from drone_rescue.temporal.kinematics import KINEMATICS_DIM

PAYLOAD_KEYS = ("features", "mask", "frame_y", "lengths")


def build_payload(windows, appearance=None) -> dict:
    """把窗口序列组装成训练 payload（变长安全）。

    ``appearance``：可选外观特征提供者 —— ``Mapping[frame_key, 向量]`` 或
    ``Callable(window, sample_index) -> 向量``；None 时特征行仅含运动学 8 维。
    行结构 = [外观(可选) ++ 运动学(KINEMATICS_DIM)]，统一 float32。
    """
    rows: list[np.ndarray] = []
    frame_y: list[int] = []
    mask_rows: list[list[bool]] = []
    lengths: list[int] = []
    labels: list[int] = []
    track_ids: list[str] = []
    app_dim: int | None = None

    for window in windows:
        for index in range(window.length):
            sample = window.samples[index]
            kin_row = np.asarray(window.sample_kinematics[index], dtype=np.float32)
            if appearance is None:
                row = kin_row
            else:
                if isinstance(appearance, Mapping):
                    app = appearance[sample.frame_key]
                else:
                    app = appearance(window, index)
                app = np.asarray(app, dtype=np.float32)
                if app.ndim != 1:
                    raise ValueError(
                        f"appearance row must be 1-D for frame_key {sample.frame_key}"
                    )
                if app_dim is None:
                    app_dim = int(app.shape[0])
                elif app.shape[0] != app_dim:
                    raise ValueError(
                        f"appearance dim inconsistent: got {app.shape[0]}, expected {app_dim} "
                        f"at frame_key {sample.frame_key}"
                    )
                if not bool(app.any()):
                    raise ValueError(
                        f"zero appearance feature row forbidden (C-9: 读图失败不得以零向量"
                        f"进数据集) track {window.track_id} frame_key {sample.frame_key}"
                    )
                row = np.concatenate([app, kin_row])
            if not bool(row.any()):
                raise ValueError(
                    f"zero feature row forbidden (C-9: no zero-vector padding) "
                    f"track {window.track_id} frame_key {sample.frame_key}"
                )
            rows.append(row)
        frame_y.extend(window.sample_labels)
        mask_rows.append(window.mask)
        lengths.append(window.length)
        labels.append(window.label)
        track_ids.append(window.track_id)

    if rows:
        features = np.stack(rows).astype(np.float32)
    else:
        features = np.zeros((0, 0), dtype=np.float32)

    return {
        "features": features,
        "mask": np.asarray(mask_rows, dtype=bool),
        "frame_y": np.asarray(frame_y, dtype=np.int64),
        "lengths": np.asarray(lengths, dtype=np.int64),
        "labels": np.asarray(labels, dtype=np.int64),
        "track_ids": track_ids,
        "feature_dim": int(features.shape[1]) if rows else 0,
        "kinematics_dim": KINEMATICS_DIM,
    }
