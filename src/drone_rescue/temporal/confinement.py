"""Causal long-horizon displacement & confinement analyzer (Idea #1).

Empirical audit on R6 + R7 pure human dense 10 Hz tracks (46 tracks: 27 distress, 19 normal swim)
showed that body-scale-normalized confinement radius separates drowning victims from directional
swimmers far better at longer horizons than the 1.6 s TCN window:
  - 1.6 s: confinement AUROC = 0.6048
  - 4.0 s: confinement AUROC = 0.6679 (net_disp_body = 0.6832, straightness = 0.6738)
  - 6.0 s: confinement AUROC = 0.7105
  - 8.0 s: confinement AUROC = 0.7341

This module tracks causal (time, box, optional bg_flow) history per track, optionally removes
camera/water-current drift before integrating positions, and emits:
  - `is_progressing_swimmer`: sustained directional swimming (dampens wild-swim false alarms)
  - `is_confined_stationary`: in-place circling/bobbing (protects against false normal-swim veto;
    never triggers solo Red alone so treading water does not cause unconfirmed red alarms).
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class ConfinementConfig:
    horizons_s: tuple[float, ...] = (4.0, 6.0, 8.0)
    max_history_s: float = 10.0
    gap_reset_s: float = 0.6
    min_span_s: float = 4.0
    min_obs: int = 10
    progress_net_disp_body: float = 1.20
    progress_straightness: float = 0.55
    progress_radius_body: float = 0.65
    confined_radius_body: float = 0.40
    confined_straightness: float = 0.45
    fast_progress_min_span_s: float = 0.8
    fast_progress_min_obs: int = 6
    fast_progress_net_disp_body: float = 1.50
    fast_progress_straightness: float = 0.70


def _box_center_size(box: Iterable[float]) -> tuple[float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid bounding box: {(x1, y1, x2, y2)}")
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = max(x2 - x1, 1e-4)
    bh = max(y2 - y1, 1e-4)
    return cx, cy, math.sqrt(bw * bh)


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 1e-4
    mid = n // 2
    return 0.5 * (s[mid - 1] + s[mid]) if n % 2 == 0 else s[mid]


class TrackConfinementTracker:
    """Per-track causal multi-horizon displacement and confinement tracker."""

    def __init__(self, config: ConfinementConfig | None = None) -> None:
        self.cfg = config or ConfinementConfig()
        # Each entry: (time_s, comp_x, comp_y, body_size, raw_cx, raw_cy)
        self._hist: dict[str, deque[tuple[float, float, float, float, float, float]]] = defaultdict(deque)
        self._cum_bg: dict[str, tuple[float, float]] = {}

    def reset_track(self, track_id: str) -> None:
        self._hist.pop(str(track_id), None)
        self._cum_bg.pop(str(track_id), None)

    def evict_stale(self, now_t: float) -> int:
        cutoff = float(now_t) - max(self.cfg.max_history_s, self.cfg.gap_reset_s)
        stale = [k for k, buf in self._hist.items() if not buf or buf[-1][0] < cutoff]
        for k in stale:
            self.reset_track(k)
        return len(stale)

    def update(
        self,
        track_id: str,
        timestamp: float,
        box: Iterable[float],
        bg_flow: tuple[float, float] | None = None,
    ) -> dict:
        key = str(track_id)
        t = float(timestamp)
        if not math.isfinite(t):
            raise ValueError(f"non-finite timestamp: {t}")
        cx, cy, bsize = _box_center_size(box)
        buf = self._hist[key]

        if buf and t < buf[-1][0]:
            raise ValueError(f"out-of-order timestamp for track {key}: {t} < {buf[-1][0]}")
        if buf and t - buf[-1][0] > self.cfg.gap_reset_s:
            buf.clear()
            self._cum_bg.pop(key, None)

        bx, by = self._cum_bg.get(key, (0.0, 0.0))
        if bg_flow is not None:
            bx += float(bg_flow[0])
            by += float(bg_flow[1])
            self._cum_bg[key] = (bx, by)

        comp_x = cx - bx
        comp_y = cy - by
        if buf and t == buf[-1][0]:
            buf[-1] = (t, comp_x, comp_y, bsize, cx, cy)
        else:
            buf.append((t, comp_x, comp_y, bsize, cx, cy))

        cutoff = t - self.cfg.max_history_s
        while buf and buf[0][0] < cutoff:
            buf.popleft()
        if len(self._hist) > 512:
            self.evict_stale(t)

        span = buf[-1][0] - buf[0][0] if len(buf) >= 2 else 0.0
        ready = len(buf) >= self.cfg.min_obs and span >= self.cfg.min_span_s - 1e-6

        if not ready:
            nd_fast = pd_fast = st_fast = None
            fast_prog = False
            if len(buf) >= self.cfg.fast_progress_min_obs and span >= self.cfg.fast_progress_min_span_s - 1e-6:
                med_b = max(_median([pt[3] for pt in buf]), 1e-4)
                net_d = math.hypot(buf[-1][1] - buf[0][1], buf[-1][2] - buf[0][2])
                path_d = sum(
                    math.hypot(buf[i][1] - buf[i - 1][1], buf[i][2] - buf[i - 1][2])
                    for i in range(1, len(buf))
                )
                nd_fast = round(net_d / med_b, 4)
                pd_fast = round(path_d / med_b, 4)
                st_fast = round(net_d / max(path_d, 1e-4), 4)
                fast_prog = (
                    nd_fast >= self.cfg.fast_progress_net_disp_body
                    and st_fast >= self.cfg.fast_progress_straightness
                )
            return {
                "confinement_ready": False,
                "confinement_span_s": round(span, 3),
                "net_disp_body": nd_fast,
                "path_body": pd_fast,
                "straightness": st_fast,
                "confinement_radius": None,
                "is_progressing_swimmer": bool(fast_prog),
                "is_confined_stationary": False,
                "by_horizon": {},
            }

        by_horizon: dict[str, dict[str, float]] = {}
        primary_metrics: dict[str, float] | None = None
        for h in sorted(self.cfg.horizons_s):
            if span < h - 1e-6:
                continue
            h_cut = t - h
            seg = [pt for pt in buf if pt[0] >= h_cut - 1e-6]
            if len(seg) < 3:
                continue
            med_b = max(_median([pt[3] for pt in seg]), 1e-4)
            sx, sy = seg[0][1], seg[0][2]
            ex, ey = seg[-1][1], seg[-1][2]
            net_d = math.hypot(ex - sx, ey - sy)
            path_d = sum(
                math.hypot(seg[i][1] - seg[i - 1][1], seg[i][2] - seg[i - 1][2])
                for i in range(1, len(seg))
            )
            mx = sum(pt[1] for pt in seg) / len(seg)
            my = sum(pt[2] for pt in seg) / len(seg)
            conf_r = max(math.hypot(pt[1] - mx, pt[2] - my) for pt in seg) / med_b
            rec = {
                "net_disp_body": round(net_d / med_b, 4),
                "path_body": round(path_d / med_b, 4),
                "straightness": round(net_d / max(path_d, 1e-4), 4),
                "confinement_radius": round(conf_r, 4),
            }
            by_horizon[f"{h:.1f}s"] = rec
            # Longest satisfied horizon drives the primary decision flags.
            primary_metrics = rec

        if primary_metrics is None:
            # Fallback to entire buffered span when min_span_s < smallest horizon
            med_b = max(_median([pt[3] for pt in buf]), 1e-4)
            sx, sy = buf[0][1], buf[0][2]
            ex, ey = buf[-1][1], buf[-1][2]
            net_d = math.hypot(ex - sx, ey - sy)
            path_d = sum(
                math.hypot(buf[i][1] - buf[i - 1][1], buf[i][2] - buf[i - 1][2])
                for i in range(1, len(buf))
            )
            mx = sum(pt[1] for pt in buf) / len(buf)
            my = sum(pt[2] for pt in buf) / len(buf)
            conf_r = max(math.hypot(pt[1] - mx, pt[2] - my) for pt in buf) / med_b
            primary_metrics = {
                "net_disp_body": round(net_d / med_b, 4),
                "path_body": round(path_d / med_b, 4),
                "straightness": round(net_d / max(path_d, 1e-4), 4),
                "confinement_radius": round(conf_r, 4),
            }

        nd = primary_metrics["net_disp_body"]
        st = primary_metrics["straightness"]
        cr = primary_metrics["confinement_radius"]
        is_prog = (
            nd >= self.cfg.progress_net_disp_body
            and st >= self.cfg.progress_straightness
            and cr >= self.cfg.progress_radius_body
        )
        is_conf = (
            cr <= self.cfg.confined_radius_body
            and st <= self.cfg.confined_straightness
        )
        return {
            "confinement_ready": True,
            "confinement_span_s": round(span, 3),
            "net_disp_body": nd,
            "path_body": primary_metrics["path_body"],
            "straightness": st,
            "confinement_radius": cr,
            "is_progressing_swimmer": bool(is_prog),
            "is_confined_stationary": bool(is_conf),
            "by_horizon": by_horizon,
        }


def enrich_evidence_with_confinement(
    rows: list[dict],
    *,
    config: ConfinementConfig | None = None,
    camera_shifts_by_sha: dict[str, dict[int, tuple[float, float]]] | None = None,
) -> list[dict]:
    """Return a copy of cached motion-branch rows enriched with causal confinement fields."""
    out_rows: list[dict] = []
    for row in rows:
        tracker = TrackConfinementTracker(config)
        sha = str(row.get("video_sha256") or "")
        cam_map = (camera_shifts_by_sha or {}).get(sha, {})
        new_ev: list[dict] = []
        prev_frame_by_track: dict[str, int] = {}
        sorted_cam_frames = sorted(cam_map)
        for obs in row.get("evidence", []):
            tid = str(obs["track"])
            fi = int(obs.get("frame", -1))
            bg_flow = None
            prev_fi = prev_frame_by_track.get(tid)
            if prev_fi is not None and fi > prev_fi and sorted_cam_frames:
                sx = 0.0
                sy = 0.0
                found = False
                for cf in sorted_cam_frames:
                    if prev_fi < cf <= fi:
                        dx, dy = cam_map[cf]
                        sx += float(dx)
                        sy += float(dy)
                        found = True
                    elif cf > fi:
                        break
                if found:
                    bg_flow = (sx, sy)
            prev_frame_by_track[tid] = fi
            info = tracker.update(
                tid,
                float(obs["time"]),
                obs["box"],
                bg_flow=bg_flow,
            )
            item = dict(obs)
            item["confinement_ready"] = info["confinement_ready"]
            item["net_disp_body"] = info["net_disp_body"]
            item["straightness"] = info["straightness"]
            item["confinement_radius"] = info["confinement_radius"]
            item["is_progressing_swimmer"] = info["is_progressing_swimmer"]
            item["is_confined_stationary"] = info["is_confined_stationary"]
            new_ev.append(item)
        nr = dict(row)
        nr["evidence"] = new_ev
        out_rows.append(nr)
    return out_rows
