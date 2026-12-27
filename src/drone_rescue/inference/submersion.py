"""Generalized in-water prolonged submersion watchdog with trajectory traceback (Idea #2).

Works across both fixed cameras (pools, ponds, rivers) and moving drones / open water:
  1. Excludes non-submersion disappearances (border exits, vessel/deck overlap, short noisy tracks).
  2. Projects submerged positions forward using optional camera-motion shifts `(dx_cam, dy_cam)`;
     cancels watches whose projected location leaves the visible field of view (`fov_exited`).
  3. Matches brand-new interior unmatched tracks appearing within an adaptive reachable dive
     radius `R(dt) = (base + speed * dt) * body_size` to suppress far-resurface diving false alarms.
  4. Uses a causal 3-8 s pre-disappearance traceback to select risk-adaptive timers:
       - Prior distress / circling / area-shrinking -> fast Yellow (7 s) / Red (14 s)
       - Calm swimming / intentional dive          -> wide Yellow (16 s) / Red (26 s)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Iterable


@dataclass(frozen=True)
class SubmersionPolicy:
    enabled: bool = True
    border_margin: float = 0.05
    min_track_duration_s: float = 1.5
    min_track_obs: int = 5
    vanish_gap_s: float = 0.6
    distress_yellow_s: float = 7.0
    distress_red_s: float = 14.0
    calm_yellow_s: float = 16.0
    calm_red_s: float = 26.0
    resurface_base_body: float = 1.5
    resurface_speed_body_per_s: float = 1.6
    max_watch_s: float = 45.0
    traceback_horizon_s: float = 8.0
    outbound_margin: float = 0.12
    def __post_init__(self) -> None:
        if not (0.0 <= self.border_margin < 0.45):
            raise ValueError("border_margin must be in [0, 0.45)")
        if not (0.0 < self.distress_yellow_s < self.distress_red_s <= self.max_watch_s):
            raise ValueError("expected 0 < distress_yellow_s < distress_red_s <= max_watch_s")
        if not (0.0 < self.calm_yellow_s < self.calm_red_s <= self.max_watch_s):
            raise ValueError("expected 0 < calm_yellow_s < calm_red_s <= max_watch_s")
        if self.vanish_gap_s <= 0 or self.max_resurface_radius_norm <= 0:
            raise ValueError("vanish_gap_s and max_resurface_radius_norm must be positive")

    distress_min_high_risk_obs: int = 4
    distress_min_confined_obs: int = 3
    dedup_watch_body_mult: float = 1.5
    max_resurface_radius_norm: float = 0.85


def _box_metrics(box: Iterable[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid bounding box: {(x1, y1, x2, y2)}")
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = max(x2 - x1, 1e-4)
    bh = max(y2 - y1, 1e-4)
    return cx, cy, math.sqrt(bw * bh), bw * bh


def _is_interior(cx: float, cy: float, margin: float) -> bool:
    return margin <= cx <= (1.0 - margin) and margin <= cy <= (1.0 - margin)


@dataclass
class _TrackMemory:
    track_id: str
    first_seen: float
    last_seen: float
    obs_count: int
    first_interior: bool
    first_box: tuple[float, float, float, float]
    last_box: tuple[float, float, float, float]
    last_vessel: bool = False
    traceback: deque[dict] = field(default_factory=deque)


@dataclass
class SubmergedCandidate:
    track_id: str
    vanished_at: float
    last_frame: int
    projected_point: tuple[float, float]
    body_size: float
    mode: str
    yellow_s: float
    red_s: float
    traceback: list[dict]
    yellow_emitted: bool = False
    red_emitted: bool = False


class SubmersionWatchdog:
    """Tracks active swimmers and raises graded alerts on prolonged in-water disappearance."""

    def __init__(self, policy: SubmersionPolicy | None = None) -> None:
        self.policy = policy or SubmersionPolicy()
        self._active: dict[str, _TrackMemory] = {}
        self._watching: dict[str, SubmergedCandidate] = {}
        self.stats: dict[str, int] = {
            "armed": 0,
            "resurfaced_dive": 0,
            "fov_exited": 0,
            "border_exit": 0,
            "vessel_exit": 0,
            "short_track_ignored": 0,
            "yellow_alerts": 0,
            "red_alerts": 0,
        }

    def _classify_traceback(self, mem: _TrackMemory) -> tuple[str, float, float]:
        tb = list(mem.traceback)
        prog_obs = sum(1 for x in tb if x.get("is_progressing_swimmer"))
        if prog_obs >= 3:
            return "calm_dive_watch", self.policy.calm_yellow_s, self.policy.calm_red_s
        if len(tb) >= 6 and (tb[-1]["time"] - tb[0]["time"]) >= 0.8:
            med_b = max(math.sqrt(sorted(x["area"] for x in tb)[len(tb) // 2]), 1e-4)
            net_d = math.hypot(tb[-1]["cx"] - tb[0]["cx"], tb[-1]["cy"] - tb[0]["cy"])
            path_d = sum(
                math.hypot(tb[i]["cx"] - tb[i - 1]["cx"], tb[i]["cy"] - tb[i - 1]["cy"])
                for i in range(1, len(tb))
            )
            straight = net_d / max(path_d, 1e-4)
            if (net_d / med_b) >= 1.5 and straight >= 0.65:
                return "calm_dive_watch", self.policy.calm_yellow_s, self.policy.calm_red_s

        high_risk_obs = sum(1 for x in tb if float(x.get("risk", 0.0)) >= 0.60)
        confined_obs = sum(1 for x in tb if bool(x.get("is_confined_stationary", False)))
        high_action_55 = sum(1 for x in tb if float(x.get("action", 0.0)) >= 0.55)
        high_action_50 = sum(1 for x in tb if float(x.get("action", 0.0)) >= 0.50)
        shrank = False
        if len(tb) >= 8:
            q = max(1, len(tb) // 4)
            start_a = sum(float(x["area"]) for x in tb[:q]) / q
            end_a = sum(float(x["area"]) for x in tb[-q:]) / q
            if start_a > 1e-6 and (end_a / start_a) <= 0.65:
                shrank = True
        if (
            high_risk_obs >= self.policy.distress_min_high_risk_obs
            or (confined_obs >= self.policy.distress_min_confined_obs and high_action_55 >= 3)
            or (shrank and high_action_50 >= 3)
        ):
            return "distress_traceback", self.policy.distress_yellow_s, self.policy.distress_red_s
        return "calm_dive_watch", self.policy.calm_yellow_s, self.policy.calm_red_s

    def _try_arm(self, mem: _TrackMemory, last_frame: int) -> None:
        duration = mem.last_seen - mem.first_seen
        if duration < self.policy.min_track_duration_s or mem.obs_count < self.policy.min_track_obs:
            self.stats["short_track_ignored"] += 1
            return
        if mem.last_vessel:
            self.stats["vessel_exit"] += 1
            return
        cx, cy, bsize, _ = _box_metrics(mem.last_box)
        if not _is_interior(cx, cy, self.policy.border_margin):
            self.stats["border_exit"] += 1
            return
        om = self.policy.outbound_margin
        if not _is_interior(cx, cy, om):
            tb = list(mem.traceback)
            recent = [pt for pt in tb if mem.last_seen - pt["time"] <= 1.0 + 1e-6]
            ref = recent[0] if recent else (tb[0] if tb else None)
            vx = (cx - ref["cx"]) if ref is not None else 0.0
            vy = (cy - ref["cy"]) if ref is not None else 0.0
            fcx, fcy, _, _ = _box_metrics(mem.first_box)
            if (
                (cx < om and (vx < -0.005 or fcx < 0.06))
                or (cx > 1.0 - om and (vx > 0.005 or fcx > 0.94))
                or (cy < om and (vy < -0.005 or fcy < 0.06))
                or (cy > 1.0 - om and (vy > 0.005 or fcy > 0.94))
            ):
                self.stats["border_exit"] += 1
                return
        for cand in self._watching.values():
            if (
                abs(mem.last_seen - cand.vanished_at) <= 2.0
                and math.hypot(cx - cand.projected_point[0], cy - cand.projected_point[1])
                <= self.policy.dedup_watch_body_mult * max(bsize, cand.body_size)
            ):
                return
        mode, y_s, r_s = self._classify_traceback(mem)
        self._watching[mem.track_id] = SubmergedCandidate(
            track_id=mem.track_id,
            vanished_at=mem.last_seen,
            last_frame=last_frame,
            projected_point=(cx, cy),
            body_size=max(bsize, 0.01),
            mode=mode,
            yellow_s=y_s,
            red_s=r_s,
            traceback=list(mem.traceback),
        )
        self.stats["armed"] += 1

    def step(
        self,
        frame: int,
        timestamp: float,
        observations: list[dict],
        *,
        camera_shift: tuple[float, float] = (0.0, 0.0),
    ) -> list[dict]:
        """Advance watchdog by one frame and return newly emitted submersion events."""
        if not self.policy.enabled:
            return []

        t = float(timestamp)
        events: list[dict] = []
        dx_cam, dy_cam = float(camera_shift[0]), float(camera_shift[1])

        # 1. Project existing submerged candidates with camera motion & expire FOV exits.
        for tid in list(self._watching):
            cand = self._watching[tid]
            px = cand.projected_point[0] + dx_cam
            py = cand.projected_point[1] + dy_cam
            cand.projected_point = (px, py)
            if not _is_interior(px, py, self.policy.border_margin):
                self._watching.pop(tid, None)
                self.stats["fov_exited"] += 1
                continue
            if t - cand.vanished_at > self.policy.max_watch_s:
                self._watching.pop(tid, None)

        # 2. Update active tracks and detect brand-new interior candidates for dive re-association.
        seen_now: set[str] = set()
        new_interior: list[tuple[str, float, float]] = []
        for obs in observations:
            tid = str(obs["track"])
            seen_now.add(tid)
            box = tuple(float(v) for v in obs["box"])
            cx, cy, _, area = _box_metrics(box)
            vessel = bool(obs.get("vessel", False))

            # If the exact same track_id returns, cancel its submersion watch immediately.
            if tid in self._watching:
                self._watching.pop(tid, None)
                self.stats["resurfaced_dive"] += 1

            mem = self._active.get(tid)
            if mem is None:
                interior = _is_interior(cx, cy, self.policy.border_margin)
                mem = _TrackMemory(
                    track_id=tid,
                    first_seen=t,
                    last_seen=t,
                    obs_count=1,
                    first_interior=interior,
                    first_box=box,
                    last_box=box,
                    last_vessel=vessel,
                )
                self._active[tid] = mem
                if interior:
                    new_interior.append((tid, cx, cy))
            else:
                mem.last_seen = t
                mem.obs_count += 1
                mem.last_box = box
                mem.last_vessel = vessel
                if mem.obs_count <= 2 and mem.first_interior:
                    new_interior.append((tid, cx, cy))

            mem.traceback.append({
                "frame": int(frame),
                "time": round(t, 3),
                "cx": round(cx, 4),
                "cy": round(cy, 4),
                "area": round(area, 6),
                "risk": round(float(obs.get("risk", 0.0)), 4),
                "action": round(float(obs.get("action", 0.0)), 4),
                "is_confined_stationary": bool(obs.get("is_confined_stationary", False)),
                "is_progressing_swimmer": bool(obs.get("is_progressing_swimmer", False)),
            })
            cutoff = t - self.policy.traceback_horizon_s
            while mem.traceback and mem.traceback[0]["time"] < cutoff:
                mem.traceback.popleft()

        # 3. Adaptive reachable-radius resurface check ("扎猛子远距离浮出" suppression).
        if new_interior and self._watching:
            claimed_new: set[str] = set()
            for tid in list(self._watching):
                cand = self._watching[tid]
                dt = max(0.0, t - cand.vanished_at)
                radius = min(
                    (self.policy.resurface_base_body + self.policy.resurface_speed_body_per_s * dt) * cand.body_size,
                    self.policy.max_resurface_radius_norm,
                )
                best_match = None
                best_dist = radius
                for n_tid, nx, ny in new_interior:
                    if n_tid in claimed_new or n_tid == tid:
                        continue
                    dist = math.hypot(nx - cand.projected_point[0], ny - cand.projected_point[1])
                    if dist <= best_dist:
                        best_dist = dist
                        best_match = n_tid
                if best_match is not None:
                    claimed_new.add(best_match)
                    self._watching.pop(tid, None)
                    self.stats["resurfaced_dive"] += 1

        # 4. Arm watches for active tracks that just crossed vanish_gap_s.
        for tid in list(self._active):
            if tid in seen_now:
                continue
            mem = self._active[tid]
            if t - mem.last_seen >= self.policy.vanish_gap_s - 1e-6:
                self._active.pop(tid, None)
                last_f = int(mem.traceback[-1]["frame"]) if mem.traceback else int(frame)
                self._try_arm(mem, last_f)

        # 5. Emit graded yellow/red alerts for candidates exceeding adaptive timers.
        for tid, cand in sorted(self._watching.items()):
            dt = t - cand.vanished_at
            tb_summary = {
                "samples": len(cand.traceback),
                "start_time": cand.traceback[0]["time"] if cand.traceback else round(cand.vanished_at, 3),
                "end_time": cand.traceback[-1]["time"] if cand.traceback else round(cand.vanished_at, 3),
                "peak_risk": max((x["risk"] for x in cand.traceback), default=0.0),
                "peak_action": max((x["action"] for x in cand.traceback), default=0.0),
            }
            if not cand.yellow_emitted and dt >= cand.yellow_s - 1e-6:
                cand.yellow_emitted = True
                self.stats["yellow_alerts"] += 1
                events.append({
                    "frame": int(frame),
                    "track": tid,
                    "event": f"{tid}@submersion@{cand.last_frame}",
                    "level": "yellow",
                    "reason": "submersion_watch",
                    "submersion_mode": cand.mode,
                    "submerged_seconds": round(dt, 2),
                    "projected_point": [round(cand.projected_point[0], 4), round(cand.projected_point[1], 4)],
                    "traceback": tb_summary,
                })
            if not cand.red_emitted and dt >= cand.red_s - 1e-6:
                cand.red_emitted = True
                self.stats["red_alerts"] += 1
                events.append({
                    "frame": int(frame),
                    "track": tid,
                    "event": f"{tid}@submersion@{cand.last_frame}",
                    "level": "red",
                    "reason": "prolonged_submersion",
                    "submersion_mode": cand.mode,
                    "submerged_seconds": round(dt, 2),
                    "projected_point": [round(cand.projected_point[0], 4), round(cand.projected_point[1], 4)],
                    "traceback": tb_summary,
                })
        return events
