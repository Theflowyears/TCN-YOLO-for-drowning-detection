"""窗口构造（Task 4；与原仓库 tracklets.make_windows 同口径，缺陷 2 闭合）。

回归锁：
- 窗口长度 = 轨迹真实长度（不做 linspace/复制/插值填充），等长 ``mask`` 表达缺失；
- 溺水标签语义 = 「窗口内任意帧含溺水」（spec §5.3），不是「轨迹末帧类别」；
  实测该语义把溺水窗口 89 → 130（131 轨迹 / 168 窗口 / 1667 样本；
  伪填充重复 2688 → 1667 消除 1021 个；长度直方图 4–16，112/168=66.7% 带掩码）；
- C-6：``_project_binary`` 先校验再投影 —— ``class_id`` 越界（含 -1 哨兵）抛
  ValueError 且信息含 track 与 frame_key，**不得**把未知静默折叠成「非溺水」
  污染训练标签（FrameSample.class_id 无默认值，漏传在构造点就 TypeError）；
- **运动学在整条轨迹上算一次再按窗口切片**（逐行复制防跨窗口别名）—— 绝不在
  窗口循环里调 kinematics，否则每个窗口首帧被置零，重建缺陷 2 的假平滑
  （qoder 步骤14 实测：168 窗口首帧置零，37 个真实运动样本被谎报无运动）；
- ``_project_binary`` 校验不依赖上游：上游 Detection 仍可能带 -1 进来，两条防线都要。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from drone_rescue.config import NUM_CLASSES
from drone_rescue.temporal.kinematics import KINEMATICS_DIM, kinematics

DROWNING_CLASS = 1


@dataclass(frozen=True)
class FrameSample:
    # class_id 无默认值：漏传类别在构造点就 TypeError，而不是等到投影时才可能
    # 被发现（「未知」能被静默构造成样本的唯一入口就是这个缺省）。
    frame_key: str
    image_path: Path
    bbox: tuple[float, float, float, float]
    frame_index: int
    class_id: int


@dataclass
class Tracklet:
    track_id: str
    source_group: str
    split: str
    class_id: int
    samples: list[FrameSample] = field(default_factory=list)

    @property
    def binary_label(self) -> int:
        """轨迹末帧类别的二值投影（旧口径；窗口标签用 make_windows 的 any-frame 语义）。"""
        return _project_binary(self.class_id, context=f"track {self.track_id}")


def _project_binary(class_id: int, *, context: str = "") -> int:
    """标注类别 → 二值溺水标签（spec §5.3：只有 Drowning 是正例）。

    ``class_id == 1`` 的裸判断会把未知（-1 哨兵）静默折叠成「非溺水」即伪造
    训练标签；越界类别同理。先校验再投影，在建窗阶段就炸。合法非溺水类别
    （0 游泳、2 岸上人）照常返回 0。
    """
    if not 0 <= class_id < NUM_CLASSES:
        where = f" in {context}" if context else ""
        raise ValueError(
            f"illegal class_id={class_id} for binary label projection{where}: "
            f"legal range is 0..{NUM_CLASSES - 1}; -1 means a sample was built "
            f"without a class and must not be silently folded into 'not drowning'"
        )
    return 1 if class_id == DROWNING_CLASS else 0


@dataclass
class TemporalWindow:
    track_id: str
    source_group: str
    split: str
    label: int
    samples: list[FrameSample]
    length: int
    sample_labels: list[int]
    # 与 samples 逐项对齐的运动学向量（每项 KINEMATICS_DIM 维），由 make_windows
    # 在整条轨迹上算一次再按窗口切片 —— 让「逐窗口调用」的错误路径无处发生。
    sample_kinematics: list[list[float]] = field(default_factory=list)
    window: int = 16

    def __post_init__(self) -> None:
        # mask 的语义前提是「前 length 位对应这 length 个样本」，错位比伪填充更隐蔽。
        if not 0 <= self.length <= self.window:
            raise ValueError(
                f"window length {self.length} outside 0..{self.window} for track {self.track_id}"
            )
        if len(self.samples) != self.length:
            raise ValueError(
                f"samples({len(self.samples)}) != length({self.length}) for track {self.track_id}"
            )
        if len(self.sample_labels) != self.length:
            raise ValueError(
                f"sample_labels({len(self.sample_labels)}) != length({self.length}) "
                f"for track {self.track_id}"
            )
        if len(self.sample_kinematics) != self.length:
            raise ValueError(
                f"sample_kinematics({len(self.sample_kinematics)}) != length({self.length}) "
                f"for track {self.track_id}"
            )
        for index, row in enumerate(self.sample_kinematics):
            if len(row) != KINEMATICS_DIM:
                raise ValueError(
                    f"sample_kinematics[{index}] has {len(row)} values, expected "
                    f"{KINEMATICS_DIM} for track {self.track_id}"
                )

    @property
    def mask(self) -> list[bool]:
        return [index < self.length for index in range(self.window)]

    def to_manifest(self) -> dict:
        # 顶层键面锁定（Task 4 评审）：Task 6 经 JSON 边界消费这份字典。运动学放进
        # 每个 sample 内部 —— 样本与其运动学同进同退，序列化后不可能错位。
        return {
            "track_id": self.track_id,
            "group": self.source_group,
            "split": self.split,
            "label": self.label,
            "length": self.length,
            "window": self.window,
            "sample_labels": self.sample_labels,
            "samples": [
                {
                    "frame_key": sample.frame_key,
                    "image": str(sample.image_path),
                    "bbox": list(sample.bbox),
                    "frame_index": sample.frame_index,
                    "class_id": sample.class_id,
                    "kinematics": list(row),
                }
                for sample, row in zip(self.samples, self.sample_kinematics, strict=True)
            ],
        }


def make_windows(track: Tracklet, window: int = 16, stride: int = 8) -> list[TemporalWindow]:
    """滑窗切分。短于 window 的轨迹保留真实长度，靠 mask 表达缺失，
    绝不做插值或复制填充。

    调用位置硬约束：运动学在**整条轨迹**上算一次（kinematics_rows），再按窗口
    切片。绝不在窗口循环里对切片调 kinematics —— 本函数的规则是「轨迹第一帧
    差分为 0」，逐窗口调用会把这条规则施加到每个窗口的第一帧：起始于
    frame_index=40 的窗口会报出 dx=0、frame_gap=0，仿佛目标凭空出现，而它相对
    轨迹内真实前一帧的位移被抹掉（诚实长度之后 112/168 个窗口是短窗口，缺陷 2
    的假平滑会从运动学通道重新注入）。
    """
    if not track.samples:
        return []
    labels = [
        _project_binary(
            sample.class_id,
            context=f"track {track.track_id} frame_key {sample.frame_key}",
        )
        for sample in track.samples
    ]
    # 一次调用、输入整条轨迹：窗口内位置 t 的差分永远来自 samples[t-1] → samples[t]
    # （t 为轨迹全局下标），只有轨迹真正的第一帧为 0。
    kinematics_rows = kinematics(
        [sample.bbox for sample in track.samples],
        [sample.frame_index for sample in track.samples],
    )
    total = len(track.samples)
    if total >= window:
        starts = list(range(0, total - window + 1, max(1, stride)))
        if starts and starts[-1] != total - window:
            starts.append(total - window)
        spans = [(start, window) for start in starts]
    else:
        spans = [(0, total)]
    return [
        TemporalWindow(
            track_id=track.track_id,
            source_group=track.source_group,
            split=track.split,
            label=1 if any(labels[start : start + length]) else 0,
            samples=track.samples[start : start + length],
            length=length,
            sample_labels=labels[start : start + length],
            # 逐行复制：stride < window 时相邻窗口共享同一段 kinematics_rows，
            # 直接切片会让两个窗口的同一行是同一个 list 对象，任一侧就地归一化
            # 都会改到另一侧。1667 行的复制成本可忽略。
            sample_kinematics=[list(row) for row in kinematics_rows[start : start + length]],
            window=window,
        )
        for start, length in spans
    ]
