"""Second look at every three-second fingerprint match. Does not release quarantined sources."""
from collections import defaultdict
import json
from pathlib import Path
import cv2
import numpy as np
from v3_dvids_overlap import sources,CACHE,OUT,digest,dump
from v3_surf_audit import DEST,read


def runs(a,b,offset):
    times={t for t,x in a.items() if t+offset in b and (x^b[t+offset]).bit_count()<=4}
    return sorted(t for t in times if t+1 in times and t+2 in times)


def decode(path,seconds):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    frames={}
    try:
        indices={round(t*cap.get(5)):t for t in seconds}
        for f in range(max(indices)+1):
            if not cap.grab():
                raise ValueError('truncated original')
            if f in indices:
                ok,im=cap.retrieve()
                if not ok:
                    raise ValueError('missing sample')
                frames[indices[f]]=cv2.resize(im,(128,72),interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
    return frames


def similarity(a,b):
    if a.shape!=b.shape or len(a.shape)!=3:
        raise ValueError('different sample geometry')
    y,z=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (a,b)]
    def corr(u,v):
        u=u-u.mean()
        v=v-v.mean()
        norm=np.linalg.norm(u)*np.linalg.norm(v)
        return float((u*v).sum()/norm) if norm>1e-6 else None
    inner=(slice(8,-8),slice(14,-14))
    edges=[cv2.Laplacian(x,cv2.CV_32F)[inner] for x in (y,z)]
    return dict(mae=float(cv2.absdiff(a,b).mean()),gray=corr(y,z),center=corr(y[inner],z[inner]),
                edge=corr(*edges))


def main():
    cv2.setNumThreads(1)
    audit=read(DEST/'audit.json')
    if audit['manifest']!=digest(DEST/'manifest.json') or audit['reference']!=digest(CACHE/'report.json'):
        raise ValueError('changed fingerprint inputs')
    prior=read(CACHE/'report.json')['rows']
    files={uid:(p,h) for uid,p,h,_,_ in sources()}
    for row in read(DEST/'manifest.json'):
        if row['status']=='pending_review':
            uid=row['url'].split('/')[4]
            if uid in files:
                raise ValueError('duplicate original')
            files[uid]=(DEST/(uid+'.mp4'),row['sha256'])
    used={r[k] for r in audit['matches'] for k in ('uid','other')}
    fp={}
    for uid in used:
        p,h=files[uid]
        folder=CACHE if uid in prior else DEST/'fingerprints'
        cache=folder/(h+'.json')
        if digest(p)!=h or (uid in prior and digest(cache)!=prior[uid]['checksum']):
            raise ValueError('source mismatch')
        fp[uid]=dict(read(cache)['frames'])
    needs=defaultdict(set)
    pairs=defaultdict(list)
    for row in audit['matches']:
        a,b=row['uid'],row['other']
        offset=row['other_start']-row['start']
        times=runs(fp[a],fp[b],offset)
        if len(times)!=row['runs'] or times[0]!=row['start']:
            raise ValueError('offset mismatch')
        for t in times:
            pairs[a,b].append((t,t+offset))
            needs[a].update(range(t,t+3))
            needs[b].update(range(t+offset,t+offset+3))
    images={}
    for uid,seconds in sorted(needs.items()):
        images[uid]=decode(files[uid][0],seconds)
        print(uid,len(seconds),flush=True)
    results=[]
    for (a,b),times in pairs.items():
        scores={}
        for i,j in times:
            for k in range(3):
                x,y=i+k,j+k
                if (x,y) not in scores:
                    scores[x,y]=similarity(images[a][x],images[b][y])
        def best(metric):
            candidates=[(min(scores[i+k,j+k][metric] for k in range(3)),i,j) for i,j in times
                        if all(scores[i+k,j+k][metric] is not None for k in range(3))]
            return max(candidates,default=None)
        results.append(dict(uid=a,other=b,triples=len(times),comparisons=len(scores),
                            exact=sum(r['mae']==0 for r in scores.values()),gray=best('gray'),
                            center=best('center'),edge=best('edge'),
                            lowest_mean_mae=min(sum(scores[i+k,j+k]['mae'] for k in range(3))/3 for i,j in times)))
    report=dict(diagnostic_only=True,approved_frames=0,blind=0,source=digest(DEST/'audit.json'),
                code=digest(Path(__file__)),pairs=len(results),triples=sum(r['triples'] for r in results),
                exact=sum(r['exact'] for r in results),rows=results,
                limitation='Aligned thumbnails only. Reframing, time offsets and overlays remain possible. Quarantine unchanged.')
    dump(DEST/'comparison.json',report)
    print(report['pairs'],report['triples'],report['exact'])


if __name__=='__main__':
    main()
