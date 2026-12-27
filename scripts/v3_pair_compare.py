"""Compare the two actual cropping paths on warning-bearing clips, no role labels."""
from collections import Counter
from pathlib import Path
import json
import random
import sys

import cv2
import torch

from v3_pair_pixels import ROOT,REG,digest
from v3_pair_stream import decode,base


def compare(index,registry,tracks,frames):
    source=registry[index]
    path=Path(source['path']).resolve()
    fps=source['fps']
    rows=[]
    ignored={}
    for t in tracks:
        if t['source_sha256']!=index:
            continue
        obs=[]
        for x in sorted(frames[t['id']],key=lambda q:q['frame']):
            f=x['frame']
            b=json.loads(x['box'])
            obs.append(dict(frame=f,person=t['id'],gt=b,detections=[]))
            ignored[index,t['id'],f]=dict(person=t['id'],box=b,group=source['group_id'],view=t['view'],label=-100)
        rows.append(dict(observations=obs,source_sha256=index,canonical_group=base.canonical(source['group_id']),
                         track_id=t['id'],view=t['view'],path=str(path)))
    print('continuous',path.name,file=sys.stderr,flush=True)
    counts=Counter()
    clocks=[]
    segments=decode(path,rows,ignored,random.Random(42),counts,clocks,1)
    cap=cv2.VideoCapture(str(path))
    records=[]
    try:
        for t,seq,slots in segments:
            legacy=[]
            changed=[]
            for q,s in zip(seq,slots[0],strict=True):
                f=q['frame']
                print('seek',path.name,f,file=sys.stderr,flush=True)
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,f):
                    raise ValueError('seek')
                ok,image=cap.read()
                if not ok:
                    raise ValueError('decode')
                b=q['gt']
                crop=base.motion_patch(image,b)
                legacy.append((f/fps,b,crop) if crop else None)
                if (s is None)!=(crop is None) or (crop and not (s[2][0]==crop[0]).all()):
                    changed.append(f)
            x,m=base.features(slots[0])
            y,n=base.features(legacy)
            records.append(dict(track=t['track_id'],slots=len(seq),changed_pixels=changed,
                                valid=int(m.sum()),mask_changes=int((m!=n).sum()),max_feature_error=float((x-y).abs().max())))
    finally:
        cap.release()
    return dict(source_sha256=index,name=path.name,coverage=dict(counts),records=records)


def run():
    def load(name):
        return list(map(json.loads,(REG/(name+'.jsonl')).read_text(encoding='utf8').splitlines()))
    registry={s['sha']:s for s in load('sources')}
    frames={}
    for f in load('frames'):
        frames.setdefault(f['track'],[]).append(f)
    for h,s in registry.items():
        if Path(s['path']).stem not in sys.argv[1:]:
            continue
        report=compare(h,registry,load('tracks'),frames)
        report.update(diagnostic_only=True,role_labels_used=False,registry_sha256=digest(REG/'registry.sqlite'),
                      code={p.name:digest(p) for p in map(Path,[__file__,base.__file__,'scripts/v3_pair_stream.py'])})
        out=ROOT/'reports/pair_pixels'/('crops_'+Path(s['path']).stem+'.json')
        with out.open('x',encoding='utf8') as fp:
            json.dump(report,fp,indent=2)
        print(out,report['coverage'],flush=True)


if __name__=='__main__':
    run()
