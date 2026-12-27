"""Separate localization history from TCN evidence. Diagnostic replay only."""
from collections import Counter,defaultdict
import math
from v3_red_audit import reconstruct,TemporalPriorityGate,SignalGate,pose_adjusted_risk
from v3_decisions import O,CFG,read,combine,DualPolicy,replay,historical,digest
from v3_sources import dump
from run_v3 import sha
from drone_rescue.inference.cooperation import TrackGate


class LocalizationGate(TemporalPriorityGate):
    def __init__(self):
        super().__init__(.18,.85)
        self.localization=TrackGate(.18)

    def observe(self,time,box,confidence):
        # No risk, vote or independent person verification is attached to a detector-only sample.
        self.localization._prepare_history(time,confidence,0.,0.)
        self.localization.history.append((time,box,confidence,None,None))

    def _validate_support(self,time,box,confidence,action,verified):
        self.history.append((time,box,confidence,action,verified))
        self.localization._prepare_history(time,confidence,0.,0.)
        return self.localization._validate_support(time,box,confidence,None,verified)


def recompute(motion):
    frozen=reconstruct(motion['evidence'])
    gates=defaultdict(LocalizationGate)
    signals=defaultdict(SignalGate)
    evidence=[]
    counts=Counter()
    for tick in motion['tracking']:
        f=tick['frame']
        if abs(tick['time']-f/motion['fps'])>1e-6:
            raise ValueError('clock mismatch')
        det=defaultdict(list)
        for box,conf,cls in tick['detections']:
            if cls==0:
                det[tuple(box)].append(conf)
        for track in tick['tracks']:
            tid=track['track']
            gate=gates[tid]
            key=(f,tid)
            if key not in frozen:
                candidates=det[tuple(track['box'])]
                if len(candidates)==1 and not track['ambiguous']:
                    gate.observe(tick['time'],track['box'],candidates[0])
                    counts['before_score']+=1
                else:
                    counts['unknown_detection']+=1
                continue
            old=frozen.pop(key)
            if old['box']!=track['box'] or abs(old['time']-tick['time'])>1e-6:
                raise ValueError('unaligned measurement')
            new=gate.update(old['time'],old['box'],old['confidence'],old['window'],old['latest'],verified=old['verified'])
            if not math.isclose(new.action,old['action'],abs_tol=1e-6):
                raise ValueError('TCN action changed')
            risk=pose_adjusted_risk(signals[tid],old['time'],old['raised'],new,.85)
            counts[old['reason']+'->'+new.reason]+=1
            counts['risk_changed']+=int(abs(old['risk']-risk)>1e-6)
            counts['newly_supported']+=int(new.reason=='supported' and old['reason']!='supported')
            counts['support_lost']+=int(new.reason!='supported' and old['reason']=='supported')
            evidence.append(dict(old,reason=new.reason,risk=risk,reliability=new.reliability))
    if frozen or [(r['frame'],r['track']) for r in evidence]!=[(r['frame'],r['track']) for r in motion['evidence']]:
        raise ValueError('changed observation order')
    return dict(motion,evidence=evidence),counts


def experiment(paths,regression):
    cfg=read(CFG)
    streams={k:read(p) for k,p in paths.items()}
    before=replay(cfg,streams)
    after=dict(before,rows=[])
    totals=Counter()
    for a,b,old in zip(streams['motion']['rows'],streams['semantic']['rows'],before['rows'],strict=True):
        updated,c=recompute(a)
        totals.update(c)
        row=combine(updated,b,DualPolicy(**cfg['policy']))
        if row['semantic_result']!=old['semantic_result']:
            raise ValueError('independent video branch changed')
        after['rows'].append(row)
    if regression:
        scores=[historical(report)['graded'] for report in (before,after)]
    else:
        scores=[Counter(e['level'] for row in report['rows'] for e in row['graded']['events']) for report in (before,after)]
    return dict(inputs={k:sha(p) for k,p in paths.items()},counts=totals,before=scores[0],after=scores[1],
                clips=len(after['rows']),prediction=digest(after))


def run():
    paths=dict(motion=O/'tracking/E19/motion.json',semantic=O/'tracking/E25_clock/semantic.json')
    if {k:sha(p) for k,p in paths.items()}!=read(O/'evaluation/E26/report.json')['checksum']:
        raise ValueError('stale control')
    regression=experiment(paths,True)
    swim=O/'tracking/swim2_retrack'
    clips={}
    for row in read(swim/'report.json')['rows']:
        h=row['source']
        paths={k:swim/h/(k+'.json') for k in ('motion','semantic')}
        if any(sha(p)!=row['checksums'][k] for k,p in paths.items()):
            raise ValueError('wrong SWIM2 cache')
        clips[h]=experiment(paths,False)
    report=dict(diagnostic_only=True,selected=False,code=sha(__file__),config=sha(CFG),regression=regression,swim=clips)
    dump(O/'reports/support_clock.json',report)
    print(regression['counts'])
    for key in ('before','after'):
        print(key,[(r['hits'],r['false_alerts'],r['wrong_target']) for r in regression[key].values()])
    print([(v['counts']['newly_supported'],v['before'],v['after']) for v in clips.values()])


if __name__=='__main__':
    run()
