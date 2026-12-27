"""Compare two window policies on one decoder, one set of detections and one K5 tracker."""
from pathlib import Path
from collections import Counter
import cv2
import torch
from v3_surf_concurrent import Windows,Detection,V3TrackManager,iou,motion_patch
from v3_dvids_motion import WEIGHT,O,ROOT,sha,read
from v3_sources import dump
from v3_split import protected,canonical

DEST=O/'pretraining/concurrent'
PIN='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'


def visible(tracks,frame,detections,image):
    live={}
    for tr in tracks:
        if tr.last_index!=frame or tr.ambiguous:continue
        if sum(iou(tr.bbox,d.bbox)>.30 for d in detections)!=1:continue
        patch=motion_patch(image,tr.bbox)
        if patch is not None:live[tr.track_id]=(tr.bbox,patch)
    return live


def stream(cap,row):
    j=0
    fps=row['fps']
    for f in range(row['frames']):
        if not cap.grab():raise ValueError('truncated recording')
        if f!=round(j*fps/10):continue
        j+=1
        ok,im=cap.retrieve()
        if not ok:raise ValueError('decode failed')
        t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if abs(t-f/fps)>.05:raise ValueError('irregular timestamps')
        yield f,t,im


def extract(row,model,device):
    from itertools import islice
    cap=cv2.VideoCapture(str(ROOT/row['path']),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    arms=[Windows(False),Windows(True)]
    tracker=V3TrackManager(row['fps'],'K5')
    previous=None
    observations=[]
    try:
        frames=stream(cap,row)
        while batch:=list(islice(frames,4)):
            preds=model.predict([im for _,_,im in batch],classes=[0],conf=.25,imgsz=512,device=device,verbose=False)
            for (f,t,image),pred in zip(batch,preds,strict=True):
                det=[Detection(0,tuple(b),float(c)) for b,c in zip(pred.boxes.xyxyn.tolist(),pred.boxes.conf.tolist(),strict=True)]
                tracks=tracker.update(det,f,timestamp=t,frame=image)
                thumb=cv2.cvtColor(cv2.resize(image,(48,32)),cv2.COLOR_BGR2GRAY)
                cut=previous is not None and cv2.absdiff(previous,thumb).mean()>32
                previous=thumb
                live=visible(tracks,f,det,image)
                observations.append(dict(frame=f,time=t,cut=bool(cut),boxes={k:v[0] for k,v in live.items()},
                                         detections=[(d.bbox,d.confidence) for d in det]))
                for arm in arms:arm.step(f,t,live,cut)
    finally:cap.release()
    return dict(observations=observations,old=arms[0].windows,new=arms[1].windows)


def stats(data,arm):
    seen=set()
    frames=Counter()
    live={r['frame']:r for r in data['observations']}
    for w in data[arm]:
        k=w['track']
        if len(w['frames'])!=16 or w['x'].shape!=(16,32) or not torch.isfinite(w['x']).all():
            raise ValueError('invalid features')
        for i,(f,b,t) in enumerate(zip(w['frames'],w['boxes'],w['times'],strict=True)):
            r=live[f]
            if ((k,f) in seen or r['boxes'].get(k)!=b or t!=r['time'] or
                (i and (r['cut'] or not .05<=t-w['times'][i-1]<=.15))):
                raise ValueError('bad track lineage')
            seen.add((k,f))
            frames[f]+=1
    return dict(windows=len(data[arm]),unique_frames=len(frames),concurrent_frames=sum(n>1 for n in frames.values()))


def source(batch,uid):
    folder=O/'acquisition'/batch
    audit=read(folder/'audit.json')
    if (uid not in audit['candidates'] or uid in audit['flagged'] or audit['manifest']!=sha(folder/'manifest.json')
        or audit['attempted']!=audit['catalog']):
        raise ValueError('unscreened source')
    meta=folder/(uid+'.json')
    row=read(meta)
    groups,hashes,ids=protected()
    if (row not in read(folder/'manifest.json') or not row['rights'] or row['status']!='pending_review'
        or row['sha256'] in hashes or uid in ids or canonical('dvids:'+uid) in groups
        or ROOT/row['path']!=meta.with_suffix('.mp4') or row['sha256']!=sha(ROOT/row['path'])):
        raise ValueError('unverified recording')
    return row,sha(meta),sha(folder/'audit.json')


def run(batch,uids,device):
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if sha(WEIGHT)!=PIN:raise ValueError('wrong detector')
    model=None
    folder=DEST/batch
    folder.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path('scripts/v3_surf_concurrent.py'),Path('scripts/v3_dvids_motion.py'),
           Path('scripts/v3_pair.py'),Path('src/drone_rescue/tracking/v3.py'),
           Path('src/drone_rescue/temporal/motion.py'),Path('src/drone_rescue/temporal/kinematics.py')]
    for uid in uids:
        row,meta,audit=source(batch,uid)
        key=dict(source=row['sha256'],metadata=meta,audit=audit,model=PIN,device=device,code=[sha(p) for p in files])
        p=folder/(uid+'.pt')
        if not p.exists():
            if model is None:model=YOLO(WEIGHT)
            data=extract(row,model,device)
            torch.save(dict(key=key,diagnostic_only=True,**data),p.with_suffix('.tmp'))
            p.with_suffix('.tmp').rename(p)
        saved=torch.load(p,weights_only=True)
        if saved['key']!=key:raise ValueError('changed inputs')
        report=dict(key=key,digest=sha(p),uid=uid,old=stats(saved,'old'),new=stats(saved,'new'),
                    diagnostic_only=True,approved_frames=0,blind=0)
        dump(p.with_suffix('.json'),report)
        print(uid,report['old'],report['new'],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--pool',action='store_true')
    parser.add_argument('--device',choices=['cpu','0'],default='cpu')
    args=parser.parse_args()
    batch='rescue_pool' if args.pool else 'rescue_surf'
    ids=read(O/'acquisition'/batch/'audit.json')['candidates'] if args.pool else ['756327','693268']
    run(batch,ids,args.device)
