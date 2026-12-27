"""无头端到端烟雾：检测 → TrackManager → 候选集 → 融合 → 积分告警。

不依赖 YOLO/视频；用于 Task 24 的最短告警时长实测与 §6.2.1 回归。
"""
from __future__ import annotations

from dataclasses import dataclass

from drone_rescue.alerts import AlertStateMachine
from drone_rescue.pipeline import candidates_for, detector_log_odds, fuse_scores, logit
from drone_rescue.tracking.tracker import TrackManager


@dataclass(frozen=True)
class SmokeConfig:
    detection_mode: str = "person_agnostic"
    min_hits: int = 1
    gate: float = 0.15
    max_age: int = 3
    w: float = 0.6
    threshold: float = 0.65
    min_credit: float = 2.0
    reset_below: float = 0.4
    decay_per_frame: float = 0.5
    cooldown_seconds: float = 0.0
    min_length: int = 1
    fps: float = 25.0


def run_smoke(frames, config: SmokeConfig | None = None) -> dict:
    """``frames``：``[{"detections": [Detection...], "tcn_probability": float|None}]``。

    ``tcn_probability`` 可为标量（应用到所有候选）或 ``{track_id: probability}``。
    """
    config = config or SmokeConfig()
    manager = TrackManager(
        max_age=config.max_age, min_hits=config.min_hits, gate=config.gate
    )
    machine = AlertStateMachine(
        threshold=config.threshold,
        min_credit=config.min_credit,
        decay_per_frame=config.decay_per_frame,
        cooldown=config.cooldown_seconds,
        min_length=config.min_length,
        reset_below=config.reset_below,
        fps=config.fps,
    )
    alerts: list[dict] = []
    evidence_counts = {"temporal": 0, "none": 0}
    for frame_index, frame in enumerate(frames):
        tracks = manager.update(frame.get("detections", []), frame_index)
        candidates = candidates_for(config.detection_mode, tracks, config.min_hits)
        probability = frame.get("tcn_probability")
        for track in tracks:
            track_id = track.track_id
            if track_id not in candidates or track.last_index != frame_index:
                continue
            value = (
                probability.get(track_id)
                if isinstance(probability, dict)
                else probability
            )
            class_aware = config.detection_mode == "legacy_3class"
            fused = fuse_scores(
                logit(value) if value is not None else None,
                detector_log_odds(track.last_confidence, track.samples[-1].class_id,
                                  class_aware=class_aware),
                config.w,
                detector_only_fallback=class_aware,
            )
            evidence_counts[fused.evidence_state] += 1
            risk = fused.probability
            if risk is None:
                continue
            if machine.update(track_id, risk, frame_index):
                alerts.append({
                    "frame_index": frame_index,
                    "track_id": track_id,
                    "risk": risk,
                    "evidence_state": fused.evidence_state,
                })
    return {
        "frames": len(frames),
        "tracks": len(manager.active_tracks()) + len(manager.finished_tracks()),
        "alerts": alerts,
        "first_alert_frame": alerts[0]["frame_index"] if alerts else None,
        "evidence_counts": evidence_counts,
    }
