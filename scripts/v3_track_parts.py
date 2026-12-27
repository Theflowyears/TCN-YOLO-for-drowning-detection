"""Read only V3 detection traces, replay each tracker on exactly the same detections.

Diagnostic ground truth labels only cover the distress target. No IDF1, wrong
recovery rates or deployment conclusions. Verifies K5 replay against saved IDs.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from v3_track_eval import OUT,ROOT,STAGES,evaluate,summary,interpolate_box,cv2


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def clip_from_row(i,r,lab):
    if (Path(r['video']).name!=Path(lab['video']).name
            or r['start_frame']!=lab.get('start_frame',0) or r['end_frame']!=lab.get('end_frame')):
        raise ValueError(f'wrong clip {i}')
    stride=max(1,r['fps']/10)
    expected=[round(j*stride) for j in range(math.ceil(r['frame_count']/stride)) if round(j*stride)<r['frame_count']]
    if [f['frame'] for f in r['tracking']]!=expected:
        raise ValueError(f'wrong sample grid {i}')
    rows=[]
    for q in r['tracking']:
        f=q['frame']
        if abs(q['time']-f/r['fps'])>1e-6:
            raise ValueError('clock mismatch')
        truth=[dict(id=str(j),box=interpolate_box(b,f),distress=True)
               for j,((start,end),b) in enumerate(zip(lab['events'],lab['event_targets'],strict=True))
               if start<=f<end]
        detections=[dict(box=b,confidence=p,class_id=k) for b,p,k in q['detections']]
        rows.append(dict(frame=f,time=q['time'],truth=truth,detections=detections,recorded=q['tracks']))
    return dict(group=lab['group'],clip=i,video=r['video'],fps=r['fps'],start_frame=r['start_frame'],frames=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parts',type=Path,default=OUT/'E19/parts')
    p.add_argument('--branch',choices=('motion','semantic'),default='motion')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    path=ROOT/'outputs/joint/maritime-waterborne-rescue-diagnostic.json'
    labs=json.loads(path.read_text(encoding='utf-8-sig'))
    keys=[i for i,r in enumerate(labs) if r['events']]
    parts={i:args.parts/f'{args.branch}-{i}.json' for i in keys}
    missing=[str(name) for name in parts.values() if not name.is_file()]
    if missing:
        p.error('missing positive clips '+', '.join(missing))
    total={s:Counter() for s in STAGES}
    records=[]
    videos={}
    for i,name in parts.items():
        raw=name.read_bytes()
        r=json.loads(raw)['row']
        src=Path(r['video'])
        if src not in videos:
            videos[src]=digest(src)
        if r['video_sha256']!=videos[src]:
            raise ValueError(f'video digest mismatch {src}')
        clip=clip_from_row(i,r,labs[i])
        results=evaluate(clip)
        for s in STAGES:
            total[s].update(results[s])
        records.append(dict(clip=i,group=clip['group'],source_sha256=videos[src],
                            part_sha256=hashlib.sha256(raw).hexdigest(),
                            scores={s:summary(v,True) for s,v in results.items()}))
        print('K5 parity',i,flush=True)
    report=dict(scope='regression_positive_target_only',diagnostic_only=True,branch=args.branch,
                manifest_sha256=digest(path),k5_parity=True,clips=records,
                scores={s:summary(v,True) for s,v in total.items()})
    out=args.out or OUT/f'E19_{args.branch}_comparison.json'
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['scores']['K0'],report['scores']['K5'])


if __name__=='__main__':
    main()
