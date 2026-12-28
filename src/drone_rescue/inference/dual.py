"""Causal association and alert policy for two independently tracked streams."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from itertools import product
import logging
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from drone_rescue.inference.submersion import SubmersionPolicy, SubmersionWatchdog
from drone_rescue.tracking.geometry import centroid, iou

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DualPolicy:
    yellow: float = .60
    solo: float = .85
    fast: float = .80
    weight: float = .70
    votes: int = 8

    def __post_init__(self):
        if not (0 < self.yellow < min(self.solo,self.fast) <= max(self.solo,self.fast) <= 1
                and .6 <= self.weight <= .8 and self.votes in (8,10)):
            raise ValueError("unsupported policy")


def grid():
    return [DualPolicy(*p) for p in product((.55,.60,.65),(.80,.85,.90),(.75,.80,.85),(.6,.7,.8),(8,10))]


def fuse(a,b,weight,*,eps: float = 1e-3):
    def logit(p):
        p = max(eps,min(1.0-eps,p))
        return math.log(p/(1-p))
    return 1/(1+math.exp(-weight*logit(a)-(1-weight)*logit(b)))


def _logit_damp(p: float, penalty: float) -> float:
    """Bayesian log-odds penalty: constant evidence shift regardless of p."""
    p_c = max(1e-6, min(1.0 - 1e-6, float(p)))
    return 1.0 / (1.0 + math.exp(-(math.log(p_c / (1.0 - p_c)) - penalty)))


def _adaptive_weight(a: dict | None, default_weight: float) -> float:
    """Wave-SNR-adaptive TCN weight strictly within [0.60, 0.72] (TCN-primary)."""
    if a is None or a.get('wave_bg') is None or a.get('excess_flow') is None:
        return default_weight
    wb = max(0.0, float(a['wave_bg']))
    ex = max(0.0, float(a['excess_flow']))
    noise_ratio = min(1.0, max(0.0, (wb - 0.10) / 0.25))
    dominance = wb / (wb + ex + 1e-4)
    return 0.72 - 0.12 * noise_ratio * dominance


def cost(a,b,prev_a=None,prev_b=None):
    if abs(a['time']-b['time']) > .100001:
        return 2.
    x,y=a['box'],b['box']
    d,e=[math.hypot(r-l,v-t) for l,t,r,v in (x,y)]
    distance=math.dist(centroid(x),centroid(y))/max(d,e,1e-9)
    overlap=iou(x,y)
    if overlap<.30 and distance>=.5:
        return 2.
    value=.5*(1-overlap)+.3*min(distance,1)+.05*abs(d-e)/max(d,e,1e-9)
    if prev_a and prev_b:
        u,v=[np.subtract(centroid(r['box']),centroid(p['box'])) for r,p in ((a,prev_a),(b,prev_b))]
        denom=np.linalg.norm(u)*np.linalg.norm(v)
        if denom>1e-10:
            return value+.15*float(np.clip((1-u.dot(v)/denom)/2,0,1))
    return value/.85


def _valid_box(box) -> bool:
    if len(box) != 4:
        return False
    x1, y1, x2, y2 = (float(v) for v in box)
    return all(math.isfinite(v) for v in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1


def associate(a,b,*,strict_identity=False):
    """Both pipelines sample the same source frame clock. No look-ahead or reused boxes."""
    frames=defaultdict(lambda: ({},{}))
    for side,rows in enumerate((a,b)):
        last=-1
        for r in rows:
            f,k=r['frame'],r['track']
            if f<last or k in frames[f][side] or not math.isfinite(r['time']):
                raise ValueError("unordered or repeated observation")
            if not _valid_box(r['box']):
                raise ValueError(f"invalid bounding box: {r['box']}")
            last=f
            for name in ('risk','action','confidence'):
                if not 0<=r[name]<=1:
                    raise ValueError("invalid evidence")
            frames[f][side][k]=r
    prev=[{},{}]
    recent=defaultdict(lambda: deque(maxlen=5))
    for frame,(left,right) in sorted(frames.items()):
        for side,items in enumerate((left,right)):
            for key,row in items.items():
                p=prev[side].get(key)
                if p and row['time']<=p['time']:
                    raise ValueError("non-increasing time")
                if p and row['time']-p['time']>.400001:
                    del prev[side][key]
                    recent.pop((side,key),None)
        links,ambiguous={},set()
        if left and right:
            xs,ys=list(left),list(right)
            c=np.array([[cost(left[x],right[y],prev[0].get(x),prev[1].get(y)) for y in ys] for x in xs])
            ii,jj=linear_sum_assignment(np.where(c<=.55,c,1e6))
            for i,j in zip(ii,jj):
                if c[i,j]>.55:
                    continue
                if strict_identity:
                    # A global assignment can displace both parties from their best
                    # partner. Compare the assigned edge with every competitor.
                    uncertain=(left[xs[i]].get('ambiguous',False) or right[ys[j]].get('ambiguous',False)
                               or any(np.min(np.delete(t,k),initial=np.inf)-c[i,j]<.10-1e-9
                                      for t,k in ((c[i],j),(c[:,j],i))))
                else:
                    uncertain=any(len(t)>1 and np.partition(t,1)[1]-t.min()<.10 for t in (c[i],c[:,j]))
                if uncertain:
                    ambiguous.add(xs[i])
                    if strict_identity:
                        recent[0,xs[i]].clear()
                        recent[1,ys[j]].clear()
                    continue
                links[xs[i]]=(ys[j],float(1-c[i,j]))
        reverse={y:x for x,(y,_) in links.items()}
        for side,items in enumerate((left,right)):
            for key,row in items.items():
                partner=links.get(key,(None,0))[0] if side==0 else reverse.get(key)
                history=recent[side,key]
                if strict_identity and (row.get('ambiguous',False) or
                        (partner is not None and any(v is not None and v!=partner for v in history))):
                    history.clear()
                history.append(partner)
        used=set()
        for x,r in left.items():
            y,confidence=links.get(x,(None,0))
            stable=y is not None and recent[0,x].count(y)>=3 and recent[1,y].count(x)>=3
            if stable:
                used.add(y)
            status='stable' if stable else 'ambiguous' if x in ambiguous else 'pending' if y is not None else 'motion_only'
            yield r,right[y] if stable else None,status,confidence
        for y,r in right.items():
            if y not in used:
                yield None,r,'semantic_only',0.
        prev[0].update(left)
        prev[1].update(right)


@dataclass
class State:
    votes: deque = field(default_factory=deque)
    passive_votes: deque = field(default_factory=deque)
    first_seen: float | None = None
    last: float = -math.inf
    last_red: float = -math.inf
    quiet: float | None = None
    level: str = 'tracking'
    event: str | None = None
    partner: str | None = None


@dataclass(frozen=True)
class CrossVerifyPolicy:
    """Cross-verification policy coupling drowning prob (P_drown) with normal-swim deviation (S_anomaly)."""
    enabled: bool = True
    anomaly_confirm: float = .55
    anomaly_veto: float = .35
    anomaly_unknown_yellow: float = .80
    normal_damping: float = .55
    passive_guard: bool = True
    semantic_person_fallback: bool = False
    damping_mode: str = "multiplicative"
    normal_logit_penalty: float = 1.5
    borderline_logit_penalty: float = 0.35

    def __post_init__(self):
        if not (0. <= self.anomaly_veto < self.anomaly_confirm <= self.anomaly_unknown_yellow <= 1.
                and 0. < self.normal_damping <= 1.
                and self.damping_mode in ("multiplicative", "logit")
                and self.normal_logit_penalty >= 0. and self.borderline_logit_penalty >= 0.):
            raise ValueError("unsupported cross-verification policy")


def cross_verify_motion(
    pa: float,
    anomaly: float | None,
    *,
    yellow: float = .60,
    low_motion: bool = False,
    cv: CrossVerifyPolicy | None = None,
) -> dict:
    """Deterministic 4-quadrant + passive-floating guard cross-verification."""
    if cv is None or not cv.enabled or anomaly is None:
        return dict(effective_risk=pa, allow_solo_red=True, allow_fast_red=True,
                    force_yellow_review=False, suppressed_by_normality=False, quadrant='bypass')
    if not 0. <= anomaly <= 1.:
        raise ValueError("invalid anomaly score")
    if pa >= yellow:
        if anomaly >= cv.anomaly_confirm:
            return dict(effective_risk=pa, allow_solo_red=True, allow_fast_red=True,
                        force_yellow_review=False, suppressed_by_normality=False, quadrant='confirmed_abnormal')
        if cv.passive_guard and low_motion:
            return dict(effective_risk=pa, allow_solo_red=True, allow_fast_red=True,
                        force_yellow_review=True, suppressed_by_normality=False, quadrant='passive_guarded')
        if anomaly < cv.anomaly_veto:
            eff = _logit_damp(pa, cv.normal_logit_penalty) if cv.damping_mode == 'logit' else pa * cv.normal_damping
            return dict(effective_risk=eff, allow_solo_red=False, allow_fast_red=False,
                        force_yellow_review=False, suppressed_by_normality=True, quadrant='normal_swim_suppressed')
        alpha = (anomaly - cv.anomaly_veto) / max(cv.anomaly_confirm - cv.anomaly_veto, 1e-6)
        eff = (_logit_damp(pa, cv.borderline_logit_penalty * (1.0 - alpha)) if cv.damping_mode == 'logit'
               else pa * (.85 + .15 * alpha))
        return dict(effective_risk=eff, allow_solo_red=False, allow_fast_red=True,
                    force_yellow_review=False, suppressed_by_normality=False, quadrant='borderline_needs_video')
    if anomaly >= cv.anomaly_unknown_yellow:
        return dict(effective_risk=pa, allow_solo_red=False, allow_fast_red=False,
                    force_yellow_review=True, suppressed_by_normality=False, quadrant='unknown_anomaly_review')
    return dict(effective_risk=pa, allow_solo_red=False, allow_fast_red=False,
                force_yellow_review=False, suppressed_by_normality=False, quadrant='normal_tracking')


def decide(pairs,fps,count,policy=DualPolicy(),*,semantic_internal=False,vessel_context=True,explain=False,
           strict_identity=False,cross_verify: CrossVerifyPolicy | None = None,
           confinement_aware: bool = False,
           submersion: SubmersionPolicy | None = None,
           camera_shifts: dict[int, tuple[float, float]] | None = None,
           water_adaptive: bool = False,
           decouple_fast_review: bool = False,
           passive_dual_confirm: bool = False,
           fast_branch_min: float = 0.75,
           decouple_semantic_min: float = 0.80,
           passive_semantic_min: float = 0.85):
    if not math.isfinite(fps) or fps<=0 or count<=0:
        raise ValueError("invalid video timing")
    states=defaultdict(State)
    events,obs=[],[]
    watchdog = SubmersionWatchdog(submersion) if (submersion is not None and submersion.enabled) else None
    frame_obs_buf: list[dict] = []
    cur_frame: int | None = None
    prev_wd_frame: int | None = None
    sorted_cam_frames = sorted(camera_shifts) if camera_shifts else []

    def _sum_camera_shift(target_frame: int) -> tuple[float, float]:
        nonlocal prev_wd_frame
        if not camera_shifts:
            prev_wd_frame = target_frame
            return (0.0, 0.0)
        if prev_wd_frame is None:
            shift = camera_shifts.get(target_frame, (0.0, 0.0))
            prev_wd_frame = target_frame
            return (float(shift[0]), float(shift[1]))
        sx = sy = 0.0
        for cf in sorted_cam_frames:
            if prev_wd_frame < cf <= target_frame:
                dx, dy = camera_shifts[cf]
                sx += float(dx)
                sy += float(dy)
            elif cf > target_frame:
                break
        prev_wd_frame = target_frame
        return (sx, sy)

    def flush_watchdog(frame_idx: int) -> None:
        if watchdog is None:
            return
        shift = _sum_camera_shift(frame_idx)
        a_entries = [x for x in frame_obs_buf if x["track"].startswith("A:")]
        filtered_buf = []
        for x in frame_obs_buf:
            if x["track"].startswith("B:") and a_entries:
                bc = centroid(x["box"])
                if any(iou(x["box"], ae["box"]) >= 0.25 or math.dist(bc, centroid(ae["box"])) <= 0.08 for ae in a_entries):
                    continue
            filtered_buf.append(x)
        events.extend(watchdog.step(frame_idx, frame_idx / fps, filtered_buf, camera_shift=shift))
        frame_obs_buf.clear()

    def advance_watchdog_gaps(from_frame: int, to_frame: int) -> None:
        if watchdog is None or to_frame <= from_frame + 1:
            return
        if not (watchdog._active or watchdog._watching):
            return
        step = max(1, int(round(fps / 10.0)))
        for gf in range(from_frame + step, to_frame, step):
            shift = _sum_camera_shift(gf)
            events.extend(watchdog.step(gf, gf / fps, [], camera_shift=shift))
            if not (watchdog._active or watchdog._watching):
                break

    def transition(s,key,f,level,reason):
        if level=='yellow':
            s.event=f'{key}@{f}'
        events.append(dict(frame=f,track=key,event=s.event,level=level,reason=reason))
        s.level=level
        if level in ('lost','cleared'):
            s.level,s.event='tracking',None
            s.votes.clear()
            s.passive_votes.clear()

    def expire(s,key):
        if s.event:
            transition(s,key,math.floor((s.last+.4)*fps)+1,'lost','lost')
        s.quiet=None
        s.first_seen=None
        s.votes.clear()
        s.passive_votes.clear()

    last_obs_frame = -1
    for a,b,status,confidence in pairs:
        row=a or b
        f=row['frame']
        if not 0<=f<count or abs(row['time']-f/fps)>.001:
            raise ValueError('invalid timestamp')
        if f < last_obs_frame:
            raise ValueError(f'non-monotonic frame index: {f} < {last_obs_frame}')
        last_obs_frame = f
        t=f/fps
        key=('A:' if a else 'B:')+str(row['track'])
        s=states[key]
        if t-s.last>.400001:
            expire(s,key)
        if s.first_seen is None:
            s.first_seen=t
        s.last=t
        verified=bool(a and a['verified'] and a['reason']=='supported')
        valid_a=bool(a and a['reason'] not in ('weak_only','unconfirmed'))
        valid_b=bool(b and b['valid_steps']>=8 and b['reason']=='supported')
        if explain or strict_identity:
            verified=verified and not a.get('ambiguous',False) and a.get('valid_steps',0)>=3
            valid_b=valid_b and not b.get('ambiguous',False) and (not a or status=='stable')
        if strict_identity and row.get('ambiguous',False):
            s.votes.clear()
            s.passive_votes.clear()
            valid_a=False
        fallback_verified=False
        if (cross_verify is not None and cross_verify.enabled and cross_verify.semantic_person_fallback
                and a is not None and not verified and a.get('reason')=='unverified_person'
                and a.get('valid_steps',0)>=8 and not a.get('ambiguous',False)
                and b is not None and status=='stable' and valid_b):
            verified=True
            fallback_verified=True
        pa_raw=(a['action']*.95 if fallback_verified else a['risk']) if verified else 0.
        anomaly_val=a.get('anomaly') if a else None
        low_motion_val=bool(a.get('low_motion',False)) if a else False
        confined_flag=bool(a.get('is_confined_stationary',False)) if (confinement_aware and a) else False
        progressing_flag=bool(a.get('is_progressing_swimmer',False)) if (confinement_aware and a) else False
        cv_res=cross_verify_motion(pa_raw,anomaly_val,yellow=policy.yellow,
                                   low_motion=low_motion_val or confined_flag,cv=cross_verify) if cross_verify else None
        pa=cv_res['effective_risk'] if cv_res else pa_raw
        allow_solo_conf=True
        strong_prog=bool(
            progressing_flag
            and a is not None
            and (a.get('net_disp_body') or 0.0)>=1.8
            and (a.get('straightness') or 0.0)>=0.80
        )
        if progressing_flag and (pa_raw<.90 or strong_prog):
            pa=pa*.75
            allow_solo_conf=False
        pb=b['action'] if valid_b else 0.
        w_fuse = _adaptive_weight(a, policy.weight) if water_adaptive else policy.weight
        joint=fuse(pa,pb,w_fuse) if verified and valid_b else pa if a else pb
        if cv_res and cv_res['suppressed_by_normality']:
            motion_yellow=valid_a and pa>=policy.yellow
        else:
            motion_yellow=valid_a and max(a['action'],pa)>=policy.yellow
        unknown_anomaly=bool(cv_res and valid_a and cv_res['force_yellow_review'] and not motion_yellow)
        suspect=motion_yellow or unknown_anomaly or pb>=policy.yellow
        high=verified and pa>=policy.solo and allow_solo_conf
        if semantic_internal:
            high=valid_b and pb>=policy.solo
        elif cv_res:
            high=high and cv_res['allow_solo_red']
        fast=verified and valid_b and min(pa,pb)>=fast_branch_min and joint>=policy.fast
        if cv_res:
            fast=fast and cv_res['allow_fast_red']
        fast_review_decoupled=(
            decouple_fast_review
            and a is not None and not verified and a.get('reason')=='unverified_person'
            and a.get('valid_steps',0)>=8 and not a.get('ambiguous',False)
            and b is not None and status=='stable' and valid_b and pb>=decouple_semantic_min
        )
        obs_risk=joint
        if fast_review_decoupled:
            pa_fast_raw=a['action']*.95
            cv_fast=(cross_verify_motion(pa_fast_raw,anomaly_val,yellow=policy.yellow,
                                         low_motion=low_motion_val or confined_flag,cv=cross_verify)
                     if cross_verify else None)
            pa_fast=cv_fast['effective_risk'] if cv_fast else pa_fast_raw
            allow_fast_cv=cv_fast['allow_fast_red'] if cv_fast else True
            if progressing_flag and (pa_fast_raw<.90 or strong_prog):
                pa_fast=pa_fast*.75
            joint_fast=fuse(pa_fast,pb,w_fuse)
            fast=allow_fast_cv and min(pa_fast,pb)>=fast_branch_min and joint_fast>=policy.fast
            obs_risk=joint_fast
        if vessel_context and a and a.get('vessel'):
            fast=False
        partner=b['track'] if b else None
        if partner!=s.partner:
            s.votes=deque(((tm,m if strict_identity else y,h,False,m) for tm,y,h,_,m in s.votes))
            s.partner=partner
        passive_support=bool(
            passive_dual_confirm
            and a is not None and a.get('valid_steps',0)>=8 and not a.get('ambiguous',False)
            and a.get('reason') not in ('weak_only','unconfirmed')
            and not progressing_flag
            and (low_motion_val or confined_flag)
            and b is not None and status=='stable' and valid_b and pb>=passive_semantic_min
            and not (vessel_context and a.get('vessel'))
        )
        s.votes.append((t,suspect,high,fast,motion_yellow))
        while len(s.votes) > 12 and t - s.votes[0][0] > 1.15:
            s.votes.popleft()
        s.passive_votes.append((t,passive_support))
        while len(s.passive_votes) > 25 and t - s.passive_votes[0][0] > 2.45:
            s.passive_votes.popleft()
        is_dense_rate = len(s.votes) >= 6 and (s.votes[-1][0] - s.votes[-6][0]) < 0.30
        recent=[x for x in s.votes if t - x[0] <= 0.45] if is_dense_rate else list(s.votes)[-5:]
        if s.level=='tracking' and suspect and sum(x[1] for x in recent)>=3:
            if unknown_anomaly and not motion_yellow:
                y_reason='anomaly_review'
            elif motion_yellow if (strict_identity or cv_res) else (valid_a and a['action']>=policy.yellow):
                y_reason='motion'
            else:
                y_reason='video_review'
            transition(s,key,f,'yellow',y_reason)
        low=(verified or (not a and valid_b)) and not suspect
        s.quiet=(t if s.quiet is None else s.quiet) if low else None
        if s.level=='yellow' and s.quiet is not None and t-s.quiet>=1.2-1e-6:
            transition(s,key,f,'cleared','reliable_low')
        highs=[x[0] for x in s.votes if x[2]]
        quick=[x[0] for x in recent if x[3]]
        passive_ts=[tm for tm,ok in s.passive_votes if ok]
        solo=high and len(highs)>=policy.votes and t-highs[0]>=.7-1e-6
        both=(fast and len(quick)>=4 and t-quick[0]>=.3-1e-6
              and (not confinement_aware or (s.first_seen is not None and t-s.first_seen>=1.0-1e-6)))
        passive_red=passive_support and len(passive_ts)>=policy.votes and t-passive_ts[0]>=.7-1e-6
        if s.level=='yellow' and t-s.last_red>=8 and (solo or both or passive_red):
            transition(s,key,f,'red','agreement' if both else 'persistent_video' if semantic_internal else 'persistent_motion' if solo else 'passive_dual_confirm')
            s.last_red=t
        obs.append(dict(frame=f,time=t,track=key,box=row['box'],event=s.event,level=s.level,
                        motion_id=a['track'] if a else None,semantic_id=partner,
                        motion=pa if a else None,semantic=pb if b else None,risk=obs_risk,
                        action=row['action'],verified=verified,reason=row['reason'],
                        match=status,match_confidence=confidence,valid_motion=valid_a,
                        valid_semantic=valid_b,
                        review_requested=(pb>=policy.yellow and pa<policy.yellow) or bool(cv_res and cv_res['force_yellow_review']),
                        disagreement=bool(valid_b and verified and (pa>=policy.yellow)!=(pb>=policy.yellow)),
                        vessel=bool(a and a.get('vessel'))))
        if decouple_fast_review:
            obs[-1]['fast_review_decoupled']=fast_review_decoupled
        if passive_dual_confirm:
            obs[-1]['passive_dual_support']=passive_support
        if cv_res:
            obs[-1].update(anomaly=anomaly_val,low_motion=low_motion_val,
                           cv_quadrant=cv_res['quadrant'],
                           suppressed_by_normality=cv_res['suppressed_by_normality'],
                           raw_motion_risk=pa_raw if a else None,
                           fallback_verified=fallback_verified)
        if explain:
            reason=('confirmed' if s.level=='red' else 'no_motion' if not a else
                    'unverified_person' if not (verified or fast_review_decoupled) else 'identity_ambiguous' if status=='ambiguous' else
                    'insufficient_duration' if high or fast else 'below_threshold')
            obs[-1].update(solo_votes=len(highs),fast_votes=len(quick),block_reason=reason,
                           predicted=row.get('predicted'),filtered=row.get('filtered'),
                           identity=row.get('identity'),partner_box=b['box'] if a and b else None,
                           valid_steps=row.get('valid_steps'),uncertainty=row.get('uncertainty'))
        if watchdog is not None:
            if cur_frame is not None and f != cur_frame:
                flush_watchdog(cur_frame)
                advance_watchdog_gaps(cur_frame, f)
            cur_frame = f
            frame_obs_buf.append(dict(
                track=key,
                box=row['box'],
                risk=obs_risk,
                action=row['action'],
                vessel=bool(a and a.get('vessel')),
                is_confined_stationary=confined_flag,
                is_progressing_swimmer=progressing_flag,
            ))
    if watchdog is not None and cur_frame is not None:
        flush_watchdog(cur_frame)
        advance_watchdog_gaps(cur_frame, count)
    for key,s in states.items():
        if (count-1)/fps-s.last>.400001:
            expire(s,key)
    out = dict(events=sorted(events,key=lambda x:x['frame']),observations=obs)
    if watchdog is not None:
        out['submersion_stats'] = dict(watchdog.stats)
    return out

