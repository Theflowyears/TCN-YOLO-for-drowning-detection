"""Causal, track-local alert transitions and target-specific research metrics."""
from collections import Counter, deque
from dataclasses import dataclass
import math
from statistics import median
from itertools import groupby

from drone_rescue.evaluation.video_alerts import interpolate_box, flag_overlapping_alerts
from drone_rescue.tracking.geometry import iou


@dataclass(frozen=True)
class Policy:
    suspect: float = .58
    confirm: float = .92
    votes: int = 2
    credit: float = 7.
    fast: int = 4
    gap: float = .4
    cooldown: float = 8.
    clear: float = 1.2
    verified_suspect: float | None = None
    raised_confirm: float | None = None
    raised_votes: int = 3

    def __post_init__(self):
        if not 0 < self.suspect < self.confirm <= 1 or not 2 <= self.votes <= 5 or self.fast < self.votes:
            raise ValueError("invalid alert thresholds")
        if self.verified_suspect is not None and not 0 < self.verified_suspect <= self.suspect:
            raise ValueError('invalid verified threshold')
        if self.raised_confirm is not None and not .65 <= self.raised_confirm < self.confirm:
            raise ValueError("invalid motion threshold for raised arms")
        if type(self.raised_votes) is not int or not 3 <= self.raised_votes <= 5:
            raise ValueError("invalid raised arm votes")
        if not all(math.isfinite(x) and x > 0 for x in (self.credit,self.gap,self.cooldown,self.clear)):
            raise ValueError("invalid timing")


def transitions(evidence, fps, count, policy=Policy()):
    """Require motion + independent verification for red. A missing reviewer is not a negative."""
    if not math.isfinite(fps) or fps <= 0 or count < 1:
        raise ValueError("invalid time base")
    states, events, observations = {}, [], []
    prev = -1

    def close(k, s, frame, reason):
        if s["level"] in ("yellow","red"):
            events.append(dict(frame=frame, track=k, event=s["event"], level=reason, reason=reason))
        s.update(level="tracking", credit=0., high=0, event=None)
        s["recent"].clear()

    for row in evidence:
        f,k = row["frame"], row["track"]
        t = f/fps
        if not prev <= f < count or f < 0 or type(f) is not int:
            raise ValueError("out-of-order frame")
        prev = f
        if k not in states:
            states[k] = dict(level="tracking", last=None, high=0, credit=0., recent=deque(maxlen=5),
                             last_red=-math.inf, event=None, last_support=-math.inf)
        s = states[k]
        dt = .1 if s["last"] is None else t - s["last"]
        if dt<=0:
            raise ValueError("duplicate observation")
        if dt > policy.gap + 1e-6:
            close(k,s,math.floor((s["last"]+policy.gap)*fps)+1,"lost")
            dt=.1
        s["last"]=t
        action, risk = row["action"], row["risk"]
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (risk,action)):
            raise ValueError("invalid score")
        verified = row.get("verified") is True and row["reason"]=="supported"
        threshold=policy.verified_suspect if verified and policy.verified_suspect is not None else policy.suspect
        abnormal = max(action,risk)>=threshold and row["reason"] not in ("weak_only","unconfirmed")
        if abnormal:
            s["last_support"]=t
        while s["recent"] and t-s["recent"][0][0]>.45+1e-6:
            s["recent"].popleft()
        signal = (policy.raised_confirm is not None and verified and abnormal
                  and row.get("raised") is True and min(action,risk) >= policy.raised_confirm)
        s["recent"].append((t,abnormal,signal))
        if s["level"]=="tracking" and sum(v for _,v,_ in s["recent"])>=policy.votes and abnormal:
            s["event"]=f"{k}@{f}"
            s["level"]="yellow"
            events.append(dict(frame=f,track=k,event=s["event"],level="yellow",reason=row["reason"]))
        if s["level"]!="tracking" and t-s["last_support"] >= policy.clear:
            close(k,s,f,"cleared")
        if verified and risk>=policy.confirm:
            s["credit"]=min(policy.credit,s["credit"]+min(1.,dt*10))
            s["high"]=(s["high"]+1 if dt<=.16 else 1) if risk>=max(.98,policy.confirm) else 0
        else:
            s["high"]=0
            s["credit"]=max(0.,s["credit"]-dt*(10 if action<.4 else 5))
        signals = [ts for ts,_,present in s["recent"] if present] if signal else []
        repeated = len(signals)>=policy.raised_votes and t-signals[0]>=.19
        standard = risk>=policy.confirm and (s["credit"]>=policy.credit or s["high"]>=policy.fast)
        if (s["level"]=="yellow" and verified and t-s["last_red"]>=policy.cooldown
                and (standard or repeated)):
            s.update(level="red",last_red=t)
            events.append(dict(frame=f,track=k,event=s["event"],level="red",
                               reason="raised_motion" if not standard else
                               ("fast" if s["high"]>=policy.fast else "credit")))
        observations.append(dict(row,level=s["level"],event=s["event"],credit=round(s["credit"],5)))
    for k,s in states.items():
        if s["last"] is not None and (count-1)/fps-s["last"]>policy.gap+1e-6:
            close(k,s,math.floor((s["last"]+policy.gap)*fps)+1,"lost")
    events.sort(key=lambda r:r['frame'])
    trace=dict(fps=fps,boxes=[(o['frame'],o['track'],o['box']) for o in observations if o.get('box')])
    for level in ('yellow','red'):
        notices=[e for e in events if e['level']==level]
        if len(notices)<2:
            continue
        raw=[dict(frame_index=e['frame'],track_id=e['track']) for e in notices]
        for event,marked in zip(notices,flag_overlapping_alerts(trace,raw,policy.cooldown),strict=True):
            previous=marked['possible_duplicate_of']
            if previous is not None:
                event['possible_duplicate_of']=notices[previous]['event']
    return dict(events=events,observations=observations)


def measure(rows,level):
    stats=Counter()
    delays=[]
    matched_indices={}
    background=duration=dwell=0.
    for row in rows:
        fps=row["fps"]
        duration+=row['frame_count']/fps
        boxes={(o["frame"],o["track"]):o["box"] for o in row["graded"]["observations"]}
        active_since={}
        for transition in row['graded']['events']:
            event=transition['event']
            if event in active_since:
                dwell+=(transition['frame']-active_since.pop(event))/fps
            if transition['level']==level:
                active_since[event]=transition['frame']
        dwell+=sum((row['frame_count']-start)/fps for start in active_since.values())
        targets=list(zip(row["events"],row.get("event_targets",[]),strict=True))
        stats["events"]+=len(targets)
        covered=end=0
        for (first,last),_ in sorted(targets,key=lambda t:t[0][0]):
            if not 0<=first<last<=row['frame_count']:
                raise ValueError('invalid event bounds')
            covered+=max(0,last-max(end,first))
            end=max(end,last)
        background+=(row['frame_count']-covered)/fps
        matched=set()
        notices=sorted((e for e in row['graded']['events'] if e['level']==level),key=lambda e:e['frame'])
        for f,batch in groupby(notices,key=lambda e:e['frame']):
            active=[i for i,((a,b),_) in enumerate(targets) if a<=f<b]
            choices={}
            for ev in batch:
                stats['notifications']+=1
                box=boxes.get((f,ev['track']))
                if not active:
                    stats['outside']+=1
                elif not box:
                    stats['missing']+=1
                else:
                    scores=sorted(((iou(box,interpolate_box(targets[i][1],f)),i) for i in active),reverse=True)
                    if scores[0][0]<.30:
                        stats['wrong_target']+=1
                    else:
                        choices[len(choices)]=[i for v,i in scores if v>=.30 and i not in matched]
            # Augment within this frame so an ambiguous box cannot steal a unique match.
            owner={}
            def assign(j,seen):
                for i in choices[j]:
                    if i in seen:
                        continue
                    seen.add(i)
                    if i not in owner or assign(owner[i],seen):
                        owner[i]=j
                        return True
                return False
            for j in sorted(choices,key=lambda j:len(choices[j])):
                if not assign(j,set()):
                    stats['duplicate']+=1
            for i in owner:
                matched.add(i)
                delays.append((f-targets[i][0][0])/fps)
                matched_indices[stats['events']-len(targets)+i]=delays[-1]
    false=stats["outside"]+stats["wrong_target"]+stats["missing"]
    return dict(stats,matched_indices=matched_indices,hits=len(delays),recall=len(delays)/stats["events"] if stats["events"] else None,
                false_alerts=false,background_seconds=background,track_seconds=dwell,
                notifications_per_hour=stats['notifications']*3600/duration if duration else None,
                false_per_minute=false*60/background if background else None,
                median_delay=median(delays) if delays else None,
                p90_delay=sorted(delays)[math.ceil(.9*len(delays))-1] if delays else None)

