"""Paired crop-context diagnostic. Never writes training records or overrides a role."""
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
import cv2
from v3_auto_review import OUT,R,WEIGHT,prepare,rows,crop,read,sha,verdict,REV,PROMPTS
from v3_pair import align,iou


def wide(image,box):
    h,w=image.shape[:2]
    a,b,c,d=box
    radius=max(64,2*max((c-a)*w,(d-b)*h))
    x,y=(a+c)*w/2,(b+d)*h/2
    l,t=max(0,int(x-radius)),max(0,int(y-radius))
    r,v=min(w,int(x+radius)),min(h,int(y+radius))
    return image[t:v,l:r],(l/w,t/h,(r-l)/w,(v-t)/h)


def match(target,neighbors,transform,boxes):
    l,t,w,h=transform
    detections=[dict(track_id=i,box=(l+a*w,t+b*h,l+c*w,t+d*h)) for i,(a,b,c,d) in enumerate(boxes)]
    hit=align([dict(gt=b) for b in [target,*neighbors]],detections)[0]
    count=sum(iou(target,d['box'])>=.30 for d in detections)
    return (count if count>1 or hit else 0),bool(count and not hit)


def run():
    from ultralytics import YOLO
    sources,jobs,excluded=prepare()
    old=read(OUT/'automatic.json')
    if (old['teacher']!=REV or old['prompts']!=PROMPTS or old['registry_sha256']!=sha(R/'registry.sqlite')
        or old['inputs_sha256']!=sha(OUT/'people.json') or old['detector']!=sha(WEIGHT)
        or sha(WEIGHT)!=read('configs/dual_v3.json')['motion']['review']['sha256']):
        raise ValueError('stale evidence')
    tracks={t['id']:t for t in rows('tracks')}
    conflicts={k for r in rows('identity_overlap') if r['overlap_frames'] for k in r['tracks']}
    targets=defaultdict(dict)
    for f in rows('frames'):
        k=f['track']
        targets[tracks[k]['source_sha256'],f['frame']][k]=json.loads(f['box'])
    samples={(r['source_sha256'],x['frame'],r['track']):x for r in old['rows'] for x in r['observations']}
    model=YOLO(str(WEIGHT))
    results=defaultdict(list)
    batch=[]
    def flush():
        if not batch:return
        preds=model.predict([z[0] for z in batch],imgsz=384,device='cpu',conf=.15,classes=[0],verbose=False)
        for (_,key,transform),pred in zip(batch,preds,strict=True):
            h,f,k=key
            people=targets[h,f]
            n,ambiguous=match(people[k],[b for j,b in people.items() if j!=k],transform,pred.boxes.xyxyn.tolist())
            x=samples[key]
            results[k].append(dict(frame=f,choice=x['choice'],previous=x['competing'],competing=n,ambiguous=ambiguous))
        batch.clear()
    for h,seq in jobs.items():
        p=Path(sources[h]['path'])
        if sha(p)!=h:raise ValueError('source changed')
        cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        try:
            last=-1
            for f,items in sorted(seq.items()):
                if last<0 or f-last>60:
                    if not cap.set(1,f):raise ValueError('seek failed')
                else:
                    for _ in range(last+1,f):
                        if not cap.grab():raise ValueError('short source')
                ok,image=cap.read()
                if not ok or abs(cap.get(1)-f-1)>.5:raise ValueError('frame mismatch')
                last=f
                for k,b in items:
                    key=h,f,k
                    ok,data=cv2.imencode('.png',crop(image,b)[0])
                    if not ok or hashlib.sha256(data).hexdigest()!=samples[key]['sha256']:
                        raise ValueError(f'changed pixels {key}')
                    im,tr=wide(image,b)
                    batch.append((im.copy(),key,tr))
                    if len(batch)==8:flush()
        finally:cap.release()
        print(p.name,len(results),flush=True)
    flush()
    if Counter(samples.keys())!=Counter((tracks[k]['source_sha256'],x['frame'],k) for k,v in results.items() for x in v):
        raise ValueError('unpaired samples')
    report=[]
    for r in old['rows']:
        k=r['track']
        obs=results[k]
        state=excluded.get(k) or verdict(tracks[k],obs,k in conflicts or any(x['ambiguous'] for x in obs))
        report.append(dict(track=k,source_sha256=r['source_sha256'],prior=r['state'],state=state,observations=obs))
    summary=dict(counts=Counter(r['state'] for r in report),
                 paired=Counter(f"{int(x['previous']==1)}->{int(x['competing']==1)}" for v in results.values() for x in v))
    print(summary)
    (OUT/'context.json').write_text(json.dumps(dict(**summary,diagnostic_only=True,records=report,
        baseline=sha(OUT/'automatic.json'),code=sha(__file__),pair=sha('scripts/v3_pair.py'),weights=sha(WEIGHT))))


if __name__=='__main__':run()
