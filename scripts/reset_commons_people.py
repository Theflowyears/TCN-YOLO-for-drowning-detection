"""Frozen detector review for the Commons originals. No class or role release."""
import bisect, math, json, cv2, numpy as np
from pathlib import Path
from reset_people import ROOT,MODEL,REVIEW,sha,review,result,save
from reset_tracks import chains
from reset_crossbatch import CACHE,OUT,overlaps

def sample_clock(p,n):
    c=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    pts=[]
    prints=[]
    try:
        while c.grab():
            t=c.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(t) or t<0 or (pts and t<=pts[-1]):raise ValueError('clock')
            if not pts or int(t)>int(pts[-1]):
                ok,im=c.retrieve()
                if not ok:raise ValueError('decode')
                g=cv2.cvtColor(cv2.resize(im,(72,64),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
                tiny=cv2.resize(g,(9,8),interpolation=cv2.INTER_AREA)
                if g.std()>=12:prints.append((int(t),int.from_bytes(np.packbits(tiny[:,1:]>tiny[:,:-1]).tobytes(),'big')))
            pts.append(t)
    finally:c.release()
    if len(pts)!=n:raise ValueError('frame count')
    ids=[bisect.bisect_left(pts,pts[0]+i/10) for i in range(int((pts[-1]-pts[0])*10)+1)]
    if len(set(ids))!=len(ids) or max(ids)>=n:raise ValueError('irregular times')
    return {i:pts[i] for i in ids},prints

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',choices=['track6','role7','role8','role9'],default='track6')
    parser.add_argument('--clock',action='store_true')
    args=parser.parse_args()
    dest=OUT.parent/'annotation'/args.batch
    dest.mkdir(exist_ok=True)
    src=OUT/args.batch
    reg=OUT.parent/'registry/reset_crossbatch'
    read=lambda p:json.loads(p.read_text(encoding='utf8'))
    jobs=[]
    for m in read(src/'manifest.json'):
        if m.get('status')=='blocked':continue
        p=ROOT/m['path']
        if (p.parent!=src or p.stem!=m['uid'] or m['blind'] or m['approved'] or m['status']!='pending_review'
            or m['license'] not in ('CC0','CC BY 3.0','CC BY-SA 4.0','CC BY-SA 3.0 nl','CC BY-SA 3.0','Public domain') or not m['credit'] or sha(p)!=m['sha256']):raise ValueError(p)
        times,prints=sample_clock(p,m['frames'])
        save(dest/(p.stem+'_clock.json'),dict(times=times,prints=prints,source=m['sha256']))
        print(p.stem,len(times),len(prints),flush=True)
        jobs.append((p,m['sha256'],times,prints))
    refs={p.stem:read(p)['frames'] for p in CACHE.glob('*.json') if len(p.stem)==64}
    for h in read(reg/'report.json')['checked']:refs[h]=read(reg/(h+'.json'))['frames']
    for prev_batch in ['track6','role7','role8','role9']:
        if prev_batch==args.batch:break
        for f in (OUT.parent/'annotation'/prev_batch).glob('*_clock.json'):
            prev=read(f)
            refs[prev['source']]=prev['prints']
    new={h:frames for _,h,_,frames in jobs}
    if set(refs)&set(new) or len(new)!=len(jobs):raise ValueError('duplicate')
    hits=[x for x in overlaps({**refs,**new}) if {x['uid'],x['other']}&set(new)]
    save(dest/'overlap.json',dict(previous=len(refs),matches=hits,approved=0))
    if args.clock:return
    spec=read(ROOT/'configs/dual_v3.json')['motion']['detector']
    models=[(MODEL,REVIEW),(ROOT/spec['path'],spec['sha256'])]
    if any(sha(p)!=h for p,h in models):raise ValueError('weights')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    nets=[YOLO(str(p)) for p,h in models]
    for p,h,times,_ in jobs:
        a,b=[review(p,set(times),net) for net in nets]
        r=result(a,b,set(times),h,[x[1] for x in models])
        segs=[s for s in chains(r) if len(s)>=16 and all(.05<=times[y[0]]-times[x[0]]<=.15 for x,y in zip(s,s[1:]))]
        if sha(p)!=h:raise ValueError('changed')
        save(dest/(p.stem+'.json'),dict(**r,segments=segs,times=times,training=False))
        print(p.stem,r['stats'],len(segs),len({x[0] for s in segs for x in s}),flush=True)
if __name__=='__main__':main()
