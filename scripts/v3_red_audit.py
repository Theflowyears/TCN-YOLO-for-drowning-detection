"""Follow the fixed E26 red decision path. Only historical diagnostics, never train on these labels."""
from collections import Counter,defaultdict
from math import isclose
from v3_decisions import O,CFG,read,digest,interpolate_box,iou,labelled
from v3_track_eval import Metrics,summary as track_summary
from types import SimpleNamespace
from v3_sources import dump
from run_v3 import sha
from drone_rescue.inference.cooperation import TemporalPriorityGate,SignalGate,pose_adjusted_risk,route_heads
from drone_rescue.inference.dual import DualPolicy


def reconstruct(evidence):
    gates=defaultdict(lambda:TemporalPriorityGate(.18,.85))
    signals=defaultdict(SignalGate)
    data={}
    for o in evidence:
        f,k=o['frame'],o['track']
        window,latest=route_heads(o['box'],o['surface'],o['aerial'])
        decision=gates[k].update(o['time'],o['box'],o['confidence'],window,latest,verified=o['verified'])
        risk=pose_adjusted_risk(signals[k],o['time'],o['raised'],decision,.85)
        values=dict(window=window,latest=latest,action=decision.action,risk=risk,reliability=decision.reliability)
        if (f,k) in data or decision.reason!=o['reason'] or any(not isclose(o[n],v,abs_tol=1e-6) for n,v in values.items()):
            raise ValueError(f'motion evidence mismatch at {f}/{k}')
        data[f,k]=dict(**o,instant=.65*window+.35*latest-.1*abs(window-latest),discounted=decision.risk)
    return data


def best_votes(obs,field,threshold,length=12):
    """Count only target-aligned high votes. Other samples on that track still consume slots."""
    history=defaultdict(list)
    best=0
    for o in obs:
        key=o['track']
        seq=history[key]
        if seq and o['time']-seq[-1]['time']>.400001 or o['ambiguous']:seq.clear()
        seq.append(o)
        if len(seq)>length:seq.pop(0)
        if o['aligned'] and o[field]>=threshold and not o['ambiguous']:
            best=max(best,sum(q['aligned'] and not q['ambiguous'] and q[field]>=threshold for q in seq))
    return best


def outcome(c):
    for key,reason in [('detected','no_person_detection'),('tracked','no_track'),('scored','no_tcn_window'),
                       ('action_high','no_high_action'),('supported_high','no_supported_high_action'),
                       ('risk_high','risk_discount_or_insufficient_steps')]:
        if not c[key]:return reason
    return 'duration_or_identity'


def event(row,motion,data,start,stop,boxes,policy):
    counts=Counter()
    samples=[]
    for tick in motion['tracking']:
        f=tick['frame']
        if not start<=f<stop:continue
        target=interpolate_box(boxes,f)
        counts['sampled']+=1
        counts['detected']+=any(cls==0 and iou(b,target)>=.3 for b,_,cls in tick['detections'])
        counts['tracked']+=any(iou(t['box'],target)>=.3 for t in tick['tracks'])
        counts['uncertain']+=any(iou(b,target)>=.3 for b in tick['uncertain'])
    for obs in row['graded']['observations']:
        f=obs['frame']
        if not start<=f<stop:continue
        aligned=iou(obs['box'],interpolate_box(boxes,f))>=.30
        if obs['motion_id'] is None:
            counts['video_only_high']+=aligned and obs['valid_semantic'] and obs['semantic']>=.75
            continue
        a=data[f,obs['motion_id']]
        if not isclose(obs['motion'],a['risk'] if obs['verified'] else 0.,abs_tol=1e-6):raise ValueError('changed risk')
        fast=bool(obs['verified'] and obs['valid_semantic'] and not obs['vessel']
                  and min(obs['motion'],obs['semantic'])>=.75 and obs['risk']>=policy.fast)
        samples.append(dict(**a,aligned=aligned,final=obs['motion'],fast=fast,partner=obs['semantic_id'],
                            video=obs['semantic'],match=obs['match'],joint=obs['risk'],
                            eligible=obs['verified'],solo_votes=obs['solo_votes'],fast_votes=obs['fast_votes']))
    hits=[s for s in samples if s['aligned']]
    for key,fn in dict(scored=lambda s:True,action_high=lambda s:s['action']>=policy.solo,
                       supported_high=lambda s:s['eligible'] and s['action']>=policy.solo,
                       risk_high=lambda s:s['final']>=policy.solo,verified=lambda s:s['eligible'],
                       fast=lambda s:s['fast'],paired=lambda s:s['match']=='stable',
                       motion_fast_floor=lambda s:s['final']>=.75).items():
        counts[key]=len({s['frame'] for s in hits if fn(s)})
    peaks={k:max((s[k] for s in hits),default=None) for k in
           ('window','latest','instant','action','discounted','final','solo_votes','fast_votes')}
    votes={k:best_votes(samples,k,policy.solo) for k in ('instant','action','final')}
    return dict(group=row['group'],source=row['video_sha256'],interval=[row['start_frame']+start,row['start_frame']+stop],
                counts=counts,tracks=len({s['track'] for s in hits}),peaks=peaks,aligned_votes=votes,
                reasons=Counter(s['reason'] for s in hits),solo_bottleneck=outcome(counts),details=hits)


def track_counts(row,motion):
    stats=Metrics()
    for tick in motion['tracking']:
        f=tick['frame']
        stats.c['camera']+=int(tick['camera']['applied'])
        stats.c['duplicates']+=tick['duplicates']
        stats.c['deferred']+=len(tick['uncertain'])
        truth=[dict(id=str(i),box=interpolate_box(b,f),distress=True) for i,((start,stop),b) in
               enumerate(zip(row['events'],row['event_targets'],strict=True)) if start<=f<stop]
        if truth:
            preds=[SimpleNamespace(track_id=t['track'],bbox=t['box'],identity=t['identity'],ambiguous=t['ambiguous'])
                   for t in tick['tracks']]
            stats.update(truth,preds)
    return stats.counts()


def audit(experiment):
    folder=O/'evaluation'/experiment
    report=read(folder/'replay.json')
    prev=read(folder/'report.json')
    original=experiment=='E26'
    path=O/'tracking'/('E19' if original else experiment)/'motion.json'
    cfg=read(CFG) if original else prev['cfg']
    a=read(path)
    if (sha(path)!=(prev['checksum']['motion'] if original else prev['checksum']) or digest(a['rows'])!=a['checksum'] or
        digest(cfg)!=report['config_sha256'] or report['policy']!=cfg['policy']):raise ValueError('stale inputs')
    labels=read('outputs/joint/maritime-waterborne-rescue-diagnostic.json')
    for d,base in zip(labels,read(O/'baseline/E14.json')['rows'],strict=True):
        d['video_sha256']=base['video_sha256']
    policy=DualPolicy(**cfg['policy'])
    rows=[]
    total=0
    red=[]
    tracking=Counter()
    for i,(row,motion) in enumerate(zip(labelled(report,labels),a['rows'],strict=True)):
        if any(row[k]!=motion[k] for k in ('video_sha256','start_frame','end_frame','fps')):raise ValueError('wrong clip')
        data=reconstruct(motion['evidence'])
        tracking.update(track_counts(row,motion))
        total+=len(data)
        for (start,stop),boxes in zip(row['events'],row['event_targets'],strict=True):
            result=event(row,motion,data,start,stop,boxes,policy)
            rows.append(dict(clip=i,**result))
            print(i,result['solo_bottleneck'],result['counts'],result['aligned_votes'],flush=True)
        for e in row['graded']['events']:
            if e['level']=='red':
                seq=[s for s in row['graded']['observations'] if s['track']==e['track'] and s['frame']<=e['frame']][-12:]
                red.append(dict(clip=i,event=e,observations=seq))
    summary=dict(diagnostic_only=True,parent=experiment,code=sha(__file__),source=sha(path),replay=sha(folder/'replay.json'),
                 annotated_target_only=track_summary(tracking,partial=True),
                 observations=total,events=len(rows),red_events=len(red),counts=Counter(r['solo_bottleneck'] for r in rows),
                 fast_frames=sum(r['counts']['fast'] for r in rows),rows=rows,red=red)
    dump(folder/'red_path.json',summary)
    print(summary['annotated_target_only'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',choices=['E26','K7_seam','F3_anchor'],default='E26')
    audit(p.parse_args().experiment)
