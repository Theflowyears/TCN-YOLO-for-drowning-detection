"""Reproduce K0/K5 counts and attribute per-person localization misses to each detector."""
from collections import Counter,defaultdict
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from v3_mot_tracking import OUT,DEST,CFG,PIN,ROOT,read,sha,dump,plan,annotations,summary,evaluate
from drone_rescue.tracking.geometry import iou


def assignment(truth,det):
    if not det or not truth:return set()
    costs=np.array([[iou(b,d['box']) for d in det] for b in truth.values()])
    return {list(truth)[i] for i,j in zip(*linear_sum_assignment(np.where(costs>=.30,1-costs,1e6)))
            if costs[i,j]>=.30}


def evidence(frame,pred):
    truth=frame['people']
    arms={k:assignment(truth,v) for k,v in pred.items()}
    w,h=frame['size']
    for k,(l,t,r,b) in truth.items():
        px=max((r-l)*w,(b-t)*h)
        size='tiny' if px<32 else 'small' if px<96 else 'large'
        a=k in arms['motion']
        v=k in arms['semantic']
        yield size,('both' if v else 'motion_only') if a else ('semantic_only' if v else 'neither')


def verify():
    cv2.setNumThreads(1)
    pilot=read(DEST/'pilot.json')
    report=read(OUT/'report.json')
    rebuilt=plan(annotations())
    if (report['source']!=PIN or report['manifest']!=sha(DEST/'pilot.json')
        or set(report['clips'])!={str(c['video']) for c in rebuilt['clips']} or
        any(pilot[k]!=v for k,v in read_plan(rebuilt).items())):
        raise ValueError('changed training pilot')
    hashes={r['id']:r['sha256'] for r in pilot['files']}
    if set(hashes)!={f['id'] for c in rebuilt['clips'] for f in c['frames']} or len(hashes)!=len(pilot['files']):
        raise ValueError('bad media inventory')
    sizes=defaultdict(Counter)
    days=defaultdict(Counter)
    totals=defaultdict(Counter)
    videos={}
    cfg=read(CFG)
    for clip in rebuilt['clips']:
        vid=str(clip['video'])
        inputs={str(f['id']):sha(DEST/'frames'/f"{f['id']}.jpg") for f in clip['frames']}
        if any(hashes[int(i)]!=h for i,h in inputs.items()):raise ValueError('changed image')
        preds={}
        for branch in ('motion','semantic'):
            path=OUT/f'{vid}_{branch}.json'
            saved=read(path)
            item=report['clips'][vid]['arms'][branch]
            if (item['digest']!=sha(path) or saved['key']['files']!=inputs or saved['key']['source']!=PIN
                or saved['key']['detector']!=cfg[branch]['detector']['sha256']
                or saved['key']['code'][0]!=sha(ROOT/'scripts/v3_mot_tracking.py')):
                raise ValueError('detection evidence changed')
            replay=evaluate(clip,saved['rows'])
            if replay!=saved['counts'] or replay!=item['counts']:raise ValueError('tracker replay drift')
            for stage,counts in replay.items():totals[branch,stage].update(counts)
            preds[branch]=saved['rows']
        counts=Counter()
        for i,f in enumerate(clip['frames'][::3]):
            for size,hit in evidence(f,{k:v[i]['detections'] for k,v in preds.items()}):
                sizes[size][hit]+=1
                days[clip['day']][hit]+=1
                counts[hit]+=1
        videos[vid]=counts
        print(vid,counts,flush=True)
    n=sum(sum(r.values()) for r in sizes.values())
    for (branch,stage),counts in totals.items():
        if counts['gt']!=n or summary(counts)!=report['totals'][branch]['scores'][stage]:
            raise ValueError('aggregate mismatch')
    result=dict(source=sha(OUT/'report.json'),code=sha(__file__),diagnostic_only=True,approved_frames=0,
                blind=0,people_observations=n,sizes=sizes,days=days,videos=videos)
    dump(OUT/'verified.json',result)
    print(n,dict(sizes))


def read_plan(data):
    import json
    return json.loads(json.dumps(data))


if __name__=='__main__':
    verify()
