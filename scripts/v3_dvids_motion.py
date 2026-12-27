"""E23c candidate extraction. No behavior labels. Original frames, strict K5 segments."""
import json
from collections import defaultdict
from pathlib import Path
import cv2,numpy as np,torch
from run_v3 import O,ROOT,sha,read
from v3_sources_dvids import CAT,D,media
from v3_pair import features,motion_patch
from drone_rescue.tracking.v3 import V3TrackManager
from drone_rescue.tracking.geometry import Detection,iou

OUT=O/'pretraining/dvids_new'
WEIGHT=ROOT.parent/'drone-rescue-detection/yolo26n.pt'


def window(seq):
    frames,boxes,patches,stamps=zip(*seq)
    if len(seq)!=16 or any(not .05<=t-s<=.15 for s,t in zip(stamps,stamps[1:])):
        return None
    x,m=features(list(zip(stamps,boxes,patches)))
    if not m.all() or not torch.isfinite(x).all():return None
    return dict(frames=list(frames),boxes=list(boxes),times=list(stamps),x=x,
                view='surface' if np.median([b[3]-b[1] for b in boxes])>=.05 else 'aerial')


def extract(row,model,key,device=0):
    cap=cv2.VideoCapture(str(ROOT/row['path']),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    fps=row['fps']
    tracker=V3TrackManager(fps,'K5')
    buf=[]
    tracks=defaultdict(list)
    windows=[]
    last=None
    def flush():
        nonlocal last
        if not buf:return
        results=model.predict([im for _,_,im in buf],imgsz=512,classes=[0],conf=.25,device=device,verbose=False)
        for (f,t,im),pred in zip(buf,results,strict=True):
            det=[Detection(0,tuple(b),float(c)) for b,c in zip(pred.boxes.xyxyn.tolist(),pred.boxes.conf.tolist())]
            current=tracker.update(det,f,timestamp=t,frame=im)
            thumb=cv2.cvtColor(cv2.resize(im,(48,32)),cv2.COLOR_BGR2GRAY)
            if last is not None and cv2.absdiff(last,thumb).mean()>32:tracks.clear()
            last=thumb
            live=set()
            for tr in current:
                if tr.last_index!=f or tr.ambiguous:continue
                b=tr.bbox
                if sum(iou(b,d.bbox)>.30 for d in det)!=1:continue
                patch=motion_patch(im,b)
                if patch is None:continue
                k=tr.track_id
                live.add(k)
                tracks[k].append((f,b,patch,t))
            for k in set(tracks)-live:del tracks[k]
            for k in sorted(tracks):
                if len(tracks[k])==16:
                    w=window(tracks[k])
                    if w is not None:
                        windows.append(dict(**w,track=k))
                        tracks.clear()
                        break
                    tracks[k].clear()
        buf.clear()
    try:
        j=0
        for f in range(row['frames']):
            if not cap.grab():raise ValueError('truncated')
            if f!=round(j*fps/10):continue
            j+=1
            ok,im=cap.retrieve()
            if not ok:raise ValueError('decode error')
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if abs(t-f/fps)>.05:raise ValueError('irregular timestamps require separate sampling')
            buf.append((f,t,im))
            if len(buf)==4:flush()
        flush()
    finally:cap.release()
    return dict(key=key,windows=windows,diagnostic_only=True)


def main():
    from ultralytics import YOLO
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    model=None
    dependencies=[sha(p) for p in (__file__,WEIGHT,'scripts/v3_pair.py','src/drone_rescue/tracking/v3.py',
                 'src/drone_rescue/temporal/motion.py','src/drone_rescue/temporal/kinematics.py')]
    known={x.stem.split('.')[0] for x in (ROOT/'data/external/dvids_water_rescue').glob('*.mp4')}
    old={json.loads(l)['sha'] for l in (O/'registry/sources.jsonl').read_text().splitlines()}
    done=[]
    for item in read(CAT):
        uid=item['url'].split('/')[4]
        p=D/(uid+'.json')
        if not p.exists():continue
        row=read(p)
        if (uid in known or row['sha256'] in old or row['media']!=media(item) or
            row['status']!='pending_review' or sha(ROOT/row['path'])!=row['sha256']):
            raise ValueError('duplicate, stale or held-out recording '+uid)
        old.add(row['sha256'])
        key=(sha(p),dependencies)
        out=OUT/(uid+'.pt')
        if not out.exists():
            if model is None:model=YOLO(WEIGHT)
            pack=extract(row,model,key)
            torch.save(pack,out.with_suffix('.tmp'))
            out.with_suffix('.tmp').replace(out)
        pack=torch.load(out,weights_only=True)
        if pack['key']!=key:raise ValueError('changed extraction')
        ws=pack['windows']
        assert len({f for w in ws for f in w['frames']})==16*len(ws)
        done.append(dict(uid=uid,sha256=row['sha256'],windows=len(ws),surface=sum(w['view']=='surface' for w in ws),
                         digest=sha(out),metadata=sha(p)))
        print(uid,done[-1]['windows'],done[-1]['surface'],flush=True)
    summary=dict(diagnostic_only=True,supervised=0,blind=0,clips=len(done),unique_frames=16*sum(r['windows'] for r in done),
                 surface_frames=16*sum(r['surface'] for r in done))
    (OUT/'report.json').write_text(json.dumps(dict(**summary,rows=done),indent=2))
    print(summary)


if __name__=='__main__':main()
