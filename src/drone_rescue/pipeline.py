"""端到端管线契约：log-odds 融合 + detection_mode（Task 14 + §6.2.1）。

- ``detection_mode``：``auto`` / ``legacy_3class`` / ``person_agnostic``。单一 Person
  类下 ``_is_drowning()`` 恒 False → 候选集恒空 → 告警链静默失效，故
  ``person_agnostic`` 的候选集必须是「所有达到 ``min_hits`` 的轨迹」；
- 融合用 log-odds ``w·tcn + (1-w)·yolo``。**缺时序证据默认不打分**（§6.2.1）；
  ``legacy_3class`` 的检测支兜底必须显式请求，且结果仍标 ``evidence_state="none"``；
- YOLO 支温度由调用方从 ``data/manifests/yolo_calibration.json`` 取得后转成 logit，
  本模块不读文件、不引入收缩常数、不丢 ``w`` 因子。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

DETECTION_MODES = ("auto", "legacy_3class", "person_agnostic")
DROWNING_CLASS = 1
_EPS = 1e-6


def resolve_detection_mode(num_classes: int) -> str:
    """C-2：按模型 nc 自动判定 detection_mode。"""
    if num_classes == 3:
        return "legacy_3class"
    if num_classes == 1:
        return "person_agnostic"
    raise ValueError(f"无法为 nc={num_classes} 判定 detection_mode")


def candidates_for(mode: str, tracks, min_hits: int) -> dict:
    """候选集规则：legacy 只收末帧判为 Drowning 的轨迹；person_agnostic 收全部。

    返回 ``{track_id: bbox}``；mode 必须是已解析的两态之一（``auto`` 需要模型 nc，
    由 ``resolve_detection_mode`` 先解析，避免同一函数里混入模型依赖）。
    """
    if mode not in ("legacy_3class", "person_agnostic"):
        raise ValueError(
            f"candidates_for 需要已解析的 detection_mode，收到 {mode!r}"
        )
    candidates: dict = {}
    for track in tracks:
        if track.hits < min_hits:
            continue
        if mode == "legacy_3class":
            last = track.samples[-1].class_id if track.samples else None
            if last != DROWNING_CLASS:
                continue
        candidates[track.track_id] = tuple(track.bbox)
    return candidates


@dataclass(frozen=True)
class FusedScore:
    """融合结果。``score is None`` = 无时序证据、按 §6.2.1 不打分。"""

    score: float | None
    evidence_state: str  # "temporal" | "none"

    @property
    def probability(self) -> float | None:
        if self.score is None:
            return None
        if self.score >= 0:
            return 1.0 / (1.0 + math.exp(-self.score))
        odds = math.exp(self.score)
        return odds / (1.0 + odds)


def logit(probability: float) -> float:
    p = min(max(float(probability), _EPS), 1.0 - _EPS)
    return math.log(p / (1.0 - p))


def detector_log_odds(confidence: float, class_id: int, *, class_aware: bool,
                      temperature: float = 1.0) -> float | None:
    """Return YOLO state evidence when the detector predicts drowning classes."""
    if not class_aware:
        return None
    signed = confidence if class_id == DROWNING_CLASS else -confidence
    return logit((1 + signed) / 2) / temperature


def fuse_scores(
    tcn_logit: float | None,
    yolo_logit: float | None,
    w: float,
    *,
    detector_only_fallback: bool = False,
) -> FusedScore:
    """log-odds 融合；缺时序证据默认不打分（§6.2.1）。

    ``legacy_3class`` 的候选集已被「检测器判溺水」门控，检测支兜底在该模式下安全，
    但必须由调用方显式请求；``person_agnostic`` 下 ``conf`` 只表示「有人且框可靠」，
    不得把它单独变成告警分数（T2 bystander 误报）。
    """
    if tcn_logit is None:
        score = yolo_logit if detector_only_fallback else None
        return FusedScore(score=score, evidence_state="none")
    if yolo_logit is None:
        # 检测支缺失没有定义过的兜底语义；保留时序支原值，绝不乘 w 缩短尺度。
        return FusedScore(score=float(tcn_logit), evidence_state="temporal")
    return FusedScore(
        score=w * float(tcn_logit) + (1.0 - w) * float(yolo_logit),
        evidence_state="temporal",
    )
