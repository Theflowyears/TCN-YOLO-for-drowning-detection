"""Fixed middle annotated window of every MOBDrone training clip. K5, change only input size."""
from collections import Counter
import time
import torch
import cv2
from v3_mob_detect import DEST, PIN, WEIGHT, plans, read, sha
from v3_mob_pairs import window, totals, dump
from v3_track_eval import summary

OUT=DEST.parent/'mob_resolution'
SIZES=(768,1280)


def middle(path,pack,rows):
    ws=pack['windows']
    if not ws:return None,[]
    w=ws[len(ws)//2]
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    frames=[]
    try:
        start=w['frames'][0]
        for _ in range(start):
            if not cap.grab():raise ValueError('truncated before window')
        for f in range(start,w['frames'][-1]+1):
            if not cap.grab():raise ValueError('truncated')
            if f not in w['frames']:continue
            ok,im=cap.retrieve()
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if (not ok or im.shape[:2]!=rows[f][1::-1] or abs(t-f/pack['fps'])>.05
                    or abs(cap.get(1)-1-f)>.1):raise ValueError('misaligned pixels')
            frames.append((f,t,im))
    finally:cap.release()
    if len(frames)!=16:raise ValueError('incomplete window')
    return w,frames


def predict(net,frames,size):
    output=[]
    for i in range(0,len(frames),2):
        batch=frames[i:i+2]
        predictions=net.predict([im for _,_,im in batch],imgsz=size,conf=.06,classes=[0],device=0,verbose=False)
        for (f,t,_),p in zip(batch,predictions,strict=True):
            boxes=[dict(box=b,confidence=c) for b,c in zip(p.boxes.xyxyn.tolist(),p.boxes.conf.tolist(),strict=True)
                   if b[0]<b[2] and b[1]<b[3]]
            output.append(dict(frame=f,time=t,detections=boxes))
    return output


def aggregate(records,size):
    total=Counter()
    raw=Counter()
    states=Counter()
    for r in records:
        if not r['runs']:continue
        w=r['runs'][str(size)]
        total.update(w['counts'])
        states[w['reason']]+=1
        raw.update(frames=16,overlap=sum(x>0 for x in w['raw']),strong=sum(x>=.18 for x in w['raw']),
                   missed_windows=int(not any(w['raw'])))
    return dict(summary(total,partial=True),raw=raw,states=states,unmatched=total['pred']-total['hits'])


def main():
    from ultralytics import YOLO,__version__
    if sha(WEIGHT)!=PIN:raise ValueError('wrong detector')
    net=YOLO(WEIGHT)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    baseline=read(DEST/'report.json')
    if baseline['clips']!=40:raise ValueError('incomplete base')
    checks={r['clip']:r['digest'] for r in baseline['rows']}
    deps={p:sha(p) for p in (__file__,'scripts/v3_mob_detect.py','scripts/v3_mob_pairs.py',
        'scripts/v3_track_eval.py','scripts/v3_pair.py','src/drone_rescue/tracking/v3.py',
        'src/drone_rescue/tracking/tracker.py','src/drone_rescue/tracking/geometry.py')}
    records=[]
    for path,pack,rows,selected,index in plans():
        clip=path.stem
        dest=OUT/(clip+'.json')
        key=dict(clip=clip,model=PIN,source=pack['sha256'],index=index,deps=deps,version=__version__,base=checks[clip])
        if not dest.exists():
            w,frames=middle(path,pack,rows)
            runs={}
            if w:
                base_file=DEST/(clip+'.json')
                if sha(base_file)!=checks[clip]:raise ValueError('wrong base')
                old=read(base_file)
                expected=[r for r in old['frames'] if r['frame'] in w['frames']]
                for size in SIZES:
                    torch.cuda.reset_peak_memory_stats()
                    start=time.monotonic()
                    detections=predict(net,frames,size)
                    seconds=time.monotonic()-start
                    if size==768:
                        for a,b in zip(expected,detections,strict=True):
                            if (a['frame']!=b['frame'] or len(a['detections'])!=len(b['detections'])
                                or any(max(abs(v-u) for v,u in zip([*x['box'],x['confidence']],[*y['box'],y['confidence']]))>1e-4
                                       for x,y in zip(a['detections'],b['detections']))):
                                raise ValueError('baseline prediction drift '+clip)
                    result=window(w,rows,[(*entry,d) for entry,d in zip(frames,detections,strict=True)],pack['fps'])
                    pair=result['K5']
                    runs[str(size)]=dict(reason=pair['reason'],counts=pair['counts'],raw=result['raw'],
                                         seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated(),detections=detections)
            dump(dest,dict(key=key,runs=runs,diagnostic_only=True,frames=w['frames'] if w else []))
        data=read(dest)
        if data['key']!=key:raise ValueError('changed comparison')
        records.append(data)
        print(clip,[(k,r['reason']) for k,r in data['runs'].items()],flush=True)
        dump(OUT/'report.json',dict(diagnostic_only=True,approved_frames=0,blind=0,clips=len(records),source_groups=1,
             selection='middle annotated window per nonempty clip',results={s:aggregate(records,s) for s in SIZES},
             rows=[dict(clip=r['key']['clip'],frames=r['frames'],sha256=sha(OUT/(r['key']['clip']+'.json'))) for r in records]))


if __name__=='__main__':main()
