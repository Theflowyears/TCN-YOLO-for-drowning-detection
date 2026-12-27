"""Explain fixed historical decisions without searching thresholds or fitting models."""
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from run_dual import read, O, labelled, join, DualPolicy, digest, metrics
from dual_infer import read_manifest
from drone_rescue.evaluation.video_alerts import interpolate_box
from drone_rescue.tracking.geometry import iou


def explain(row,interval,boxes,policy):
    first,end=interval
    seen=defaultdict(set)
    windows=defaultdict(lambda:deque(maxlen=12))
    best=Counter()
    scores=Counter()
    ids=set()
    def observe(name,o):
        seen[name].add(o['frame'])
    for o in row['graded']['observations']:
        f=o['frame']
        if not first<=f<end or iou(o['box'],interpolate_box(boxes,f))<.30:
            continue
        if o['motion_id'] is None:
            observe('unpaired_video',o)
            continue
        observe('motion',o)
        ids.add(o['track'])
        scores['action']=max(scores['action'],o['action'])
        if not o['verified']:
            continue
        observe('verified',o)
        scores['verified_motion']=max(scores['verified_motion'],o['motion'])
        if o['motion']>=policy.solo:
            observe('high_motion',o)
        if o['valid_semantic']:
            observe('paired',o)
            scores['paired_video']=max(scores['paired_video'],o['semantic'])
            if min(o['motion'],o['semantic'])>=.75 and o['risk']>=policy.fast and not o['vessel']:
                observe('fast',o)
    # Count only votes that actually belonged to this target. Keep intervening
    # observations and clear the fast history on any change of partner.
    for o in row['graded']['observations']:
        if o['motion_id'] is None or not first<=o['frame']<end:
            continue
        h=windows[o['track']]
        if h and o['time']-h[-1][0]>.400001:
            h.clear()
        if h and h[-1][3]!=o['semantic_id']:
            h=windows[o['track']]=deque(((t,s,False,k) for t,s,_,k in h),maxlen=12)
        ok=o['verified'] and iou(o['box'],interpolate_box(boxes,o['frame']))>=.30
        solo=ok and o['motion']>=policy.solo
        fast=(ok and o['valid_semantic'] and min(o['motion'],o['semantic'])>=.75
              and o['risk']>=policy.fast and not o['vessel'])
        h.append((o['time'],solo,fast,o['semantic_id']))
        best['solo']=max(best['solo'],sum(x[1] for x in h))
        best['fast']=max(best['fast'],sum(x[2] for x in list(h)[-5:]))
    reason=next((name for key,name in [('motion','no_motion_box'),('verified','no_person_support')]
                 if not seen[key]),None)
    if not reason:
        if not seen['high_motion'] and not seen['fast']:
            reason='no_eligible_high_score'
        elif best['solo']<policy.votes and best['fast']<4:
            reason='too_few_same_target_votes'
        else:
            reason='inspect_timing_and_existing_state'
    return dict(group=row['group'],video_sha256=row['video_sha256'],
                frames=[row['start_frame']+x for x in interval],track_count=len(ids),
                frame_counts={k:len(seen[k]) for k in ('motion','verified','high_motion','paired','fast','unpaired_video')},
                maxima=dict(scores),most_votes=dict(best),diagnostic=reason)


def main():
    path=Path('outputs/joint/maritime-waterborne-rescue-diagnostic.json')
    labels=read(path)
    for d,r in zip(labels,read_manifest(path,graded=True),strict=True):
        d['video_sha256']=r['video_sha256']
    cfg=read('configs/dual_v2.json')
    policy=DualPolicy(**cfg['policy'])
    data=[read(O/(k+'.jsonl.cache')) for k in ('motion','semantic')]
    for d,k in zip(data,('motion','semantic'),strict=True):
        if d['checksum']!=digest(d['rows']) or d['weights']!=digest(cfg[k]):
            raise ValueError('cache mismatch')
    full=labelled(read(O/'review.json'),labels)
    zero=[]
    detail=[]
    for a,b,row in zip(*[d['rows'] for d in data],full,strict=True):
        if join(a,b,policy)['graded']!=row['graded']:
            raise ValueError('review mismatch')
        for interval,boxes in zip(row['events'],row['event_targets'],strict=True):
            detail.append(explain(row,interval,boxes,policy))
        # Remove both motion scores, retaining identical detector and tracking support.
        ablated=dict(a,evidence=[dict(x,action=0.,risk=0.) for x in a['evidence']])
        zero.append(dict(row,graded=join(ablated,b,policy)['graded']))
    report=dict(diagnostic_only=True,config=digest(cfg),events=detail,
                counts=Counter(x['diagnostic'] for x in detail),
                original=metrics(full),motion_scores_zeroed=metrics(zero))
    (O/'attribution.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['counts'])
    for k in ('original','motion_scores_zeroed'):
        print(k,[(x['hits'],x['false_alerts']) for x in report[k].values()])


if __name__=='__main__':
    main()
