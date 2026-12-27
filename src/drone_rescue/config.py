"""路径、类别与管线配置契约。

Task 12 契约：CLI 字段名保留 ``min_consecutive``（对外契约不变），
构造告警状态机时以 ``min_credit=`` 传入（积分语义，见 alerts.py）。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 真实类别普查 {0: 564, 1: 1043, 2: 60}（resume-notes §2.3）
CLASS_NAMES = ["Swimming", "Drowning", "Person out of water"]
NUM_CLASSES = 3


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data: Path
    manifests: Path
    canonical: Path
    tcn_data: Path
    weights: Path
    outputs: Path

    @classmethod
    def from_root(cls, root: Path | str | None = None) -> "ProjectPaths":
        base = Path(root).resolve() if root else PROJECT_ROOT
        data = base / "data"
        return cls(
            root=base,
            data=data,
            manifests=data / "manifests",
            canonical=data / "canonical",
            tcn_data=data / "tcn",
            weights=base / "weights",
            outputs=base / "outputs",
        )


@dataclass
class PipelineConfig:
    """管线契约字段（Task 12/13/14）。默认值与参考仓库生产值对齐。"""

    # Task 12：字段名保留 min_consecutive（CLI 契约），语义由「连续帧计数」改为「积分下限的兼容入口」
    min_consecutive: int = 5
    # Task 12：积分制，低于下限按帧衰减（缺陷 5：漏积分消死区）
    credit_decay_per_frame: float = 0.5
    # I2 裁定（qoder 步骤20）：risk < reset_below → 硬清零（事件明确结束）；
    # [reset_below, threshold) 为死区。默认 0.4，与原仓库一致（2026-10-27 对齐）。
    reset_below: float = 0.4
    # Task 13：从 min_length 起发射（缺陷 7 延迟地板的唯一修法：改发射起点，只改 prune 无效）
    min_length: int = 4
    cooldown: float = 8.0
    threshold: float = 0.65
    # Task 14 / C-2：auto | legacy_3class | person_agnostic（auto 按模型 nc 判定；
    # person_agnostic 下候选集=所有达 min_hits 的轨迹，单 Person 类不静默失效）
    detection_mode: str = "auto"
    # Task 14：log-odds 融合 w·logit(p_tcn_cal) + (1-w)·logit(conf_cal)；
    # 缺时序证据时取 logit(conf_cal)，不得引入收缩常数、不得写成 (1-w)·logit(conf)
    fusion_w: float = 0.6
    # Task 10/14：YOLO 支温度文件（独立 json，不放进 TCN checkpoint）
    yolo_temperature_path: str = "data/manifests/yolo_calibration.json"
    tcn_temperature: float = 1.0

    @property
    def min_credit(self) -> float:
        """积分下限的唯一来源：与 CLI 字段同源，不允许两字段分叉。"""
        return float(self.min_consecutive)
