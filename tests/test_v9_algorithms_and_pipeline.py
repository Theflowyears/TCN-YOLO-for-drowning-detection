"""Unit tests for dual_v9 new algorithms (Idea #1 confinement, Idea #2 SubmersionWatchdog)
and backwards-compatible dual.py integration.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.inference.dual import DualPolicy, associate, decide
from drone_rescue.inference.submersion import SubmersionPolicy, SubmersionWatchdog
from drone_rescue.temporal.confinement import TrackConfinementTracker


def _box_at(cx: float, cy: float, size: float = 0.08) -> tuple[float, float, float, float]:
    h = size * 0.5
    return (cx - h, cy - h, cx + h, cy + h)


def _obs(frame: int, fps: float, track: str, box, *, risk: float = 0.1, action: float = 0.1,
         verified: bool = True, reason: str = "supported", vessel: bool = False, **extra) -> dict:
    d = {
        "frame": frame,
        "time": frame / fps,
        "track": track,
        "box": list(box),
        "risk": risk,
        "action": action,
        "confidence": 0.9,
        "verified": verified,
        "reason": reason,
        "valid_steps": 16,
        "vessel": vessel,
    }
    d.update(extra)
    return d


def test_confinement_distinguishes_progressing_swimmer_vs_circling_victim():
    trk = TrackConfinementTracker()
    # Directional swimmer moving 0.30 across frame over 6.0 s (size=0.08 -> ~3.75 body lengths)
    last_swim = None
    for k in range(61):
        t = k * 0.1
        last_swim = trk.update("swim", t, _box_at(0.20 + 0.005 * k, 0.50, 0.08))
    assert last_swim["confinement_ready"] is True
    assert last_swim["is_progressing_swimmer"] is True
    assert last_swim["is_confined_stationary"] is False
    assert last_swim["straightness"] > 0.95

    # Victim circling tightly in place (radius=0.015 vs size=0.08 -> ~0.19 body lengths)
    last_circ = None
    for k in range(61):
        t = k * 0.1
        ang = 2.0 * math.pi * (t / 2.0)
        last_circ = trk.update("victim", t, _box_at(0.50 + 0.015 * math.cos(ang), 0.50 + 0.015 * math.sin(ang), 0.08))
    assert last_circ["confinement_ready"] is True
    assert last_circ["is_confined_stationary"] is True
    assert last_circ["is_progressing_swimmer"] is False


def test_confinement_camera_motion_subtraction():
    trk = TrackConfinementTracker()
    # Apparent image drift caused purely by drone panning (+0.005/step); true position is stationary!
    last = None
    for k in range(61):
        t = k * 0.1
        bg = (0.005, 0.0) if k > 0 else None
        last = trk.update("static_in_pan", t, _box_at(0.20 + 0.005 * k, 0.50, 0.08), bg_flow=bg)
    assert last["confinement_ready"] is True
    assert last["is_progressing_swimmer"] is False
    assert last["is_confined_stationary"] is True


def test_submersion_distress_fast_timer_and_traceback():
    wd = SubmersionWatchdog(SubmersionPolicy(distress_yellow_s=7.0, distress_red_s=14.0, calm_yellow_s=16.0, calm_red_s=26.0))
    # Visible for 3 seconds struggling (risk=0.75) in interior
    for k in range(31):
        t = k * 0.1
        wd.step(k * 3, t, [{"track": "A:1", "box": _box_at(0.5, 0.5, 0.08), "risk": 0.75, "action": 0.75}])
    # Disappear at t=3.0
    emitted = []
    for k in range(31, 185):
        t = k * 0.1
        emitted.extend(wd.step(k * 3, t, []))
    levels = [(e["level"], e["reason"], e["submersion_mode"], e["submerged_seconds"]) for e in emitted]
    assert len(levels) == 2
    assert levels[0][0] == "yellow" and levels[0][1] == "submersion_watch" and levels[0][2] == "distress_traceback"
    assert 6.9 <= levels[0][3] <= 7.5
    assert levels[1][0] == "red" and levels[1][1] == "prolonged_submersion" and levels[1][2] == "distress_traceback"
    assert 13.9 <= levels[1][3] <= 14.5


def test_submersion_far_resurface_cancels_dive_false_alarm():
    wd = SubmersionWatchdog(SubmersionPolicy(calm_yellow_s=16.0, calm_red_s=26.0))
    # Calm swimmer vanishes at (0.30, 0.50) at t=2.0
    for k in range(21):
        wd.step(k * 3, k * 0.1, [{"track": "A:1", "box": _box_at(0.30, 0.50, 0.08), "risk": 0.1, "action": 0.1}])
    # At t=7.0 (dt=5.0s), brand new track resurfaces 0.50 away (well inside reachable radius (1.5+1.6*5)*0.08=0.76)
    emitted = []
    for k in range(21, 70):
        emitted.extend(wd.step(k * 3, k * 0.1, []))
    emitted.extend(wd.step(70 * 3, 7.0, [{"track": "A:99", "box": _box_at(0.75, 0.50, 0.08), "risk": 0.1, "action": 0.1}]))
    for k in range(71, 200):
        emitted.extend(wd.step(k * 3, k * 0.1, [{"track": "A:99", "box": _box_at(0.75 + 0.002 * (k - 70), 0.50, 0.08), "risk": 0.1, "action": 0.1}]))
    assert wd.stats["resurfaced_dive"] >= 1
    assert wd.stats["yellow_alerts"] == 0
    assert wd.stats["red_alerts"] == 0
    assert emitted == []


def test_submersion_drone_fov_exit_and_border_exit_ignored():
    wd = SubmersionWatchdog(SubmersionPolicy())
    # Track 1 vanishes near border -> ignored
    for k in range(21):
        wd.step(k * 3, k * 0.1, [{"track": "A:b", "box": _box_at(0.02, 0.50, 0.08), "risk": 0.1, "action": 0.1}])
    # Track 2 vanishes in interior, then drone pans strongly pushing projected point off-screen
    for k in range(25, 46):
        wd.step(k * 3, k * 0.1, [{"track": "A:m", "box": _box_at(0.45, 0.50, 0.08), "risk": 0.1, "action": 0.1}])
    for k in range(46, 120):
        wd.step(k * 3, k * 0.1, [], camera_shift=(-0.03, 0.0))
    assert wd.stats["border_exit"] == 1
    assert wd.stats["fov_exited"] == 1
    assert wd.stats["yellow_alerts"] == 0


def test_dual_decide_backwards_compatible_and_opt_in_confinement():
    fps = 10.0
    motion_obs = [
        _obs(k, fps, "1", _box_at(0.2 + 0.01 * k, 0.5), risk=0.87, action=0.87, is_progressing_swimmer=True)
        for k in range(20)
    ]
    # Default mode (confinement_aware=False): no submersion_stats key, solo red triggers normally
    res_default = decide(associate(motion_obs, []), fps, 30, DualPolicy())
    assert "submersion_stats" not in res_default
    assert any(e["level"] == "red" for e in res_default["events"])

    # With confinement_aware=True: directional progressing swimmer damped below solo red
    res_conf = decide(associate(motion_obs, []), fps, 30, DualPolicy(), confinement_aware=True)
    assert not any(e["level"] == "red" for e in res_conf["events"])


def test_water_adaptive_fusion_stays_in_tcn_primary_bounds():
    from drone_rescue.inference.dual import _adaptive_weight, fuse

    # Calm water (low wave_bg) stays near 0.72 TCN primary
    w_calm = _adaptive_weight({"wave_bg": 0.05, "excess_flow": 0.20}, 0.70)
    assert abs(w_calm - 0.72) < 1e-6

    # Very choppy water with dominant background waves shifts modestly toward Semantic, never below 0.60
    w_choppy = _adaptive_weight({"wave_bg": 0.60, "excess_flow": 0.01}, 0.70)
    assert 0.60 <= w_choppy < 0.61

    # Missing stats fall back to policy default
    assert _adaptive_weight({}, 0.70) == 0.70

    # End-to-end decide(..., water_adaptive=True) matches exact adapted fusion vs default 0.70
    fps = 10.0
    m_obs = [_obs(k, fps, "1", _box_at(0.5, 0.5), risk=0.90, action=0.90, wave_bg=0.50, excess_flow=0.01) for k in range(10)]
    s_obs = [_obs(k, fps, "9", _box_at(0.5, 0.5), risk=0.20, action=0.20) for k in range(10)]
    r_fixed = decide(associate(m_obs, s_obs), fps, 15, DualPolicy(), water_adaptive=False)
    r_adapt = decide(associate(m_obs, s_obs), fps, 15, DualPolicy(), water_adaptive=True)
    # After 3 consistent frames association becomes stable and adapted weight pulls risk slightly toward semantic (0.20)
    stable_fixed = [o for o in r_fixed["observations"] if o["match"] == "stable"][-1]["risk"]
    stable_adapt = [o for o in r_adapt["observations"] if o["match"] == "stable"][-1]["risk"]
    w_exp = _adaptive_weight({"wave_bg": 0.50, "excess_flow": 0.01}, 0.70)
    assert abs(stable_fixed - fuse(0.90, 0.20, 0.70)) < 1e-6
    assert abs(stable_adapt - fuse(0.90, 0.20, w_exp)) < 1e-6
    assert stable_adapt < stable_fixed


def test_confinement_fast_progression_before_4s():
    trk = TrackConfinementTracker()
    # Swimmer moves 0.16 in 1.0s (2.0 body-lengths, straightness=1.0)
    last_swim = None
    for k in range(11):
        last_swim = trk.update("fast_swim", k * 0.1, _box_at(0.20 + 0.016 * k, 0.50, 0.08))
    assert last_swim["confinement_ready"] is False
    assert last_swim["is_progressing_swimmer"] is True
    assert last_swim["is_confined_stationary"] is False
    assert last_swim["net_disp_body"] >= 1.5
    assert last_swim["straightness"] >= 0.7

    # Stationary circling over 1.0s stays False
    last_circ = None
    for k in range(11):
        t = k * 0.1
        ang = 2.0 * math.pi * t
        last_circ = trk.update("circ_short", t, _box_at(0.50 + 0.012 * math.cos(ang), 0.50 + 0.012 * math.sin(ang), 0.08))
    assert last_circ["confinement_ready"] is False
    assert last_circ["is_progressing_swimmer"] is False
    assert last_circ["is_confined_stationary"] is False


def test_passive_dual_confirm_rescues_motionless_and_confined_with_strict_guards():
    fps = 10.0

    def _run(m_kw, pb=0.90, *, include_a=True, include_b=True, enabled=True, n=12):
        ms = [_obs(k, fps, "1", _box_at(0.5, 0.5), **m_kw) for k in range(n)] if include_a else []
        ss = [_obs(k, fps, "9", _box_at(0.5, 0.5), risk=pb, action=pb) for k in range(n)] if include_b else []
        return decide(associate(ms, ss), fps, n + 10, DualPolicy(),
                      confinement_aware=True, vessel_context=True, passive_dual_confirm=enabled)

    # 1. Rescues motionless face-down (low_motion=True)
    r_lm = _run(dict(risk=0.08, action=0.08, low_motion=True))
    reds = [e for e in r_lm["events"] if e["level"] == "red"]
    assert reds and reds[0]["reason"] == "passive_dual_confirm"

    # 2. Rescues confined stationary circling (is_confined_stationary=True)
    r_cf = _run(dict(risk=0.35, action=0.35, is_confined_stationary=True))
    reds_cf = [e for e in r_cf["events"] if e["level"] == "red"]
    assert reds_cf and reds_cf[0]["reason"] == "passive_dual_confirm"

    # 3. Default disabled -> 0 Red and field omitted
    r_off = _run(dict(risk=0.08, action=0.08, low_motion=True), enabled=False)
    assert not any(e["level"] == "red" for e in r_off["events"])
    assert "passive_dual_support" not in r_off["observations"][0]

    # 4. Guards: video-only, active normal swimmer, progressing swimmer, pb<0.85, vessel, <8 votes
    assert not any(e["level"] == "red" for e in _run(dict(risk=0.08, action=0.08, low_motion=True), include_a=False)["events"])
    assert not any(e["level"] == "red" for e in _run(dict(risk=0.08, action=0.08, low_motion=False, is_confined_stationary=False))["events"])
    assert not any(e["level"] == "red" for e in _run(dict(risk=0.08, action=0.08, low_motion=True, is_progressing_swimmer=True))["events"])
    assert not any(e["level"] == "red" for e in _run(dict(risk=0.08, action=0.08, low_motion=True), pb=0.80)["events"])
    assert not any(e["level"] == "red" for e in _run(dict(risk=0.08, action=0.08, low_motion=True, vessel=True))["events"])
    assert not any(e["level"] == "red" for e in _run(dict(risk=0.08, action=0.08, low_motion=True), n=8)["events"])


def test_submersion_fixes_outbound_border_progressing_spike_and_ab_dedup():
    # 1. Outbound near-border exit (y=0.055 moving upward from 0.10) -> border_exit, 0 alerts
    wd_b = SubmersionWatchdog(SubmersionPolicy())
    for k in range(21):
        y = 0.10 - 0.00225 * k  # ends at 0.055 (< outbound_margin=0.12)
        wd_b.step(k * 3, k * 0.1, [{"track": "A:out", "box": _box_at(0.50, y, 0.06), "risk": 0.90, "action": 0.90}])
    for k in range(21, 180):
        wd_b.step(k * 3, k * 0.1, [])
    assert wd_b.stats["border_exit"] == 1
    assert wd_b.stats["armed"] == 0
    assert wd_b.stats["yellow_alerts"] == 0

    # 2. Progressing swimmer with noisy high risk -> calm_dive_watch (16s/26s), NOT 7s/14s
    wd_p = SubmersionWatchdog(SubmersionPolicy())
    for k in range(21):
        wd_p.step(k * 3, k * 0.1, [{
            "track": "A:prog", "box": _box_at(0.30 + 0.012 * k, 0.50, 0.06),
            "risk": 0.90, "action": 0.90, "is_progressing_swimmer": True,
        }])
    ev_early = []
    for k in range(21, 130):  # up to dt=11s
        ev_early.extend(wd_p.step(k * 3, k * 0.1, []))
    assert ev_early == []
    ev_late = []
    for k in range(130, 195):  # passes 16s calm yellow
        ev_late.extend(wd_p.step(k * 3, k * 0.1, []))
    assert any(e["level"] == "yellow" and e["submersion_mode"] == "calm_dive_watch" for e in ev_late)

    # 3. Single-frame risk spike (1 frame 0.90, rest 0.10) -> calm_dive_watch, NOT distress_traceback
    wd_s = SubmersionWatchdog(SubmersionPolicy())
    for k in range(21):
        r = 0.90 if k == 10 else 0.10
        wd_s.step(k * 3, k * 0.1, [{"track": "A:spk", "box": _box_at(0.50, 0.50, 0.06), "risk": r, "action": r}])
    ev_spk = []
    for k in range(21, 130):
        ev_spk.extend(wd_s.step(k * 3, k * 0.1, []))
    assert ev_spk == []

    # 4. Simultaneous A:1 and B:2 at same spot in decide(..., submersion=...) emit at most 1 watch
    fps = 10.0
    ms = [_obs(k, fps, "1", _box_at(0.50, 0.50, 0.08), risk=0.80, action=0.80) for k in range(21)]
    ss = [_obs(k, fps, "2", _box_at(0.50, 0.50, 0.08), risk=0.80, action=0.80) for k in range(21)]
    # Add one trailing dummy far-away obs at t=17.0s so watchdog advances
    ms.append(_obs(170, fps, "99", _box_at(0.95, 0.95, 0.04), risk=0.0, action=0.0))
    res = decide(associate(ms, ss), fps, 180, DualPolicy(), submersion=SubmersionPolicy())
    assert res["submersion_stats"]["armed"] == 1


def test_passive_votes_survive_brief_b_id_switch_and_track_age_guard():
    fps = 10.0
    # 1. Brief B-branch dropout + B-ID switch (9 -> None -> 10) on same confined A-track
    ms = [_obs(k, fps, "1", _box_at(0.50, 0.50, 0.08), risk=0.25, action=0.25, is_confined_stationary=True) for k in range(20)]
    ss = (
        [_obs(k, fps, "9", _box_at(0.50, 0.50, 0.08), risk=0.95, action=0.95) for k in range(10)]
        + [_obs(k, fps, "10", _box_at(0.50, 0.50, 0.08), risk=0.95, action=0.95) for k in range(11, 20)]
    )
    r_sw = decide(associate(ms, ss), fps, 25, DualPolicy(), confinement_aware=True, passive_dual_confirm=True)
    reds_sw = [e for e in r_sw["events"] if e["level"] == "red"]
    assert reds_sw and reds_sw[0]["reason"] == "passive_dual_confirm"

    # 2. strong_prog (disp_b=2.0, str=0.90) blocks even risk=0.98 solo AND fast Red
    mp = [_obs(k, fps, "1", _box_at(0.50, 0.50, 0.08), risk=0.98, action=0.98,
               is_progressing_swimmer=True, net_disp_body=2.0, straightness=0.90) for k in range(20)]
    sp = [_obs(k, fps, "9", _box_at(0.50, 0.50, 0.08), risk=0.95, action=0.95) for k in range(20)]
    r_sp = decide(associate(mp, sp), fps, 25, DualPolicy(), confinement_aware=True)
    assert not any(e["level"] == "red" for e in r_sp["events"])

    # 3. Newborn track (<1.0s) cannot fire agreement Red under confinement_aware=True; >=1.0s confirms normally
    mn = [_obs(k, fps, "1", _box_at(0.50, 0.50, 0.08), risk=0.82, action=0.82) for k in range(14)]
    sn = [_obs(k, fps, "9", _box_at(0.50, 0.50, 0.08), risk=0.95, action=0.95) for k in range(14)]
    r_nb = decide(associate(mn, sn), fps, 20, DualPolicy(), confinement_aware=True)
    reds_nb = [e for e in r_nb["events"] if e["level"] == "red"]
    assert reds_nb and reds_nb[0]["reason"] == "agreement" and reds_nb[0]["frame"] >= 10



