"""Candidate scene transitions for review, no source or training promotion."""
import json,cv2,numpy as np
from reset_semantic_candidates import ROOT,sha,read

def analyze(m):
    p=ROOT.parents[2]/m['path']
    if m['blind'] or m['approved'] or sha(p)!=m['sha256']:raise ValueError(p)
    cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    diffs=[]
    prev=None
    try:
        for i in range(m['frames']):
            ok,im=cap.read()
            if not ok:raise ValueError('short file')
            x=cv2.resize(im,(96,54),interpolation=cv2.INTER_AREA)
            if prev is not None:
                diffs.append(float(cv2.absdiff(prev,x).mean()))
            prev=x
    finally:cap.release()
    # Isolate obvious abrupt changes. Neither slow dissolves nor shot identity certified.
    cuts=[]
    for i,v in enumerate(diffs):
        if v<25:continue
        local=diffs[max(0,i-10):i]+diffs[i+1:i+11]
        if v>=55 or v>=4*max(1,float(np.median(local))):cuts.append(i+1)
    bounds=[0]+cuts+[m['frames']]
    return dict(source=m['sha256'],cuts=cuts,mean_abs_diff=diffs,
                candidate_intervals=list(zip(bounds,bounds[1:])),approved=0)

if __name__=='__main__':
    out=ROOT/'registry/role9_shots'
    out.mkdir(exist_ok=True)
    for m in read(ROOT/'acquisition/role9/manifest.json'):
        if m['status']!='pending_review':continue
        r=analyze(m)
        (out/(m['uid']+'.json')).write_text(json.dumps(r))
        print(m['uid'],len(r['cuts']),max(r['mean_abs_diff']),flush=True)
