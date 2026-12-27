"""Detect on the frozen MOBDrone train windows. No behavior targets or held-out claims."""
from collections import Counter
import time
import cv2
import torch
from v3_mob_ssl import inventory,schedule,OUT,V,ROOT,sha,read
from v3_sources import dump

DEST=V/'tracking/mob_person'
WEIGHT=ROOT/'weights/pretrained/yolo26m.pt'
PIN='401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7'


def plans():
    report=read(OUT/'candidate_report.json')
    for path,member,rows,exclude,key in inventory():
        file=OUT/(path.stem+'.pt')
        if sha(file)!=report['files'][path.stem] or sha(path)!=member['sha256']:
            raise ValueError('changed clip or window index')
        saved=torch.load(file,weights_only=True)
        if (saved['key'][:2]!=key[:2] or saved['sha256']!=member['sha256'] or saved['clip']!=path.stem
            or saved['excluded']!=exclude or not saved['diagnostic_only']):
            raise ValueError('wrong MOB lineage')
        # Rebuild from publisher boxes. Never consume historical motion tensors.
        windows=[dict(track=k,frames=[f for f,_ in seq],boxes=[b for _,b in seq])
                 for k,seq in schedule([r[2] for r in rows],saved['fps'],exclude)]
        for a,b in zip(windows,saved['windows'],strict=True):
            if any(a[k]!=b[k] for k in a):raise ValueError('changed sampling plan')
        pack=dict(sha256=member['sha256'],fps=saved['fps'],windows=windows)
        selected={}
        for j,w in enumerate(pack['windows']):
            if len(w['frames'])!=16:raise ValueError('wrong length')
            for f,b in zip(w['frames'],w['boxes'],strict=True):
                if f in selected or f<0 or rows[f][2].get(w['track'])!=b:
                    raise ValueError('invalid publisher alignment')
                selected[f]=j
        yield path,pack,rows,selected,report['files'][path.stem]


def images(path,pack,rows,selected):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    try:
        if abs(cap.get(5)-pack['fps'])>1e-6 or not cap.isOpened():raise ValueError('clock mismatch')
        for f in range(max(selected,default=-1)+1):
            if not cap.grab():raise ValueError('truncated')
            if f not in selected:continue
            ok,im=cap.retrieve()
            if not ok or im.shape[:2]!=rows[f][1::-1]:raise ValueError('decode failure')
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if abs(t-f/pack['fps'])>.05:raise ValueError('irregular time')
            yield f,t,im
    finally:cap.release()


def detect(model,path,pack,rows,selected,device):
    buf=[]
    result=[]
    def flush():
        preds=model.predict([r[2] for r in buf],imgsz=768,conf=.06,classes=[0],device=device,verbose=False)
        for (f,t,_),pred in zip(buf,preds,strict=True):
            detections=[dict(box=b,confidence=c) for b,c in zip(pred.boxes.xyxyn.tolist(),pred.boxes.conf.tolist(),strict=True)
                        if b[0]<b[2] and b[1]<b[3]]
            result.append(dict(frame=f,time=t,detections=detections))
        buf.clear()
    for entry in images(path,pack,rows,selected):
        buf.append(entry)
        if len(buf)==2:flush()
    if buf:flush()
    return result


def main():
    from ultralytics import YOLO,__version__
    if sha(WEIGHT)!=PIN:raise ValueError('changed generic detector')
    device=0 if torch.cuda.is_available() else 'cpu'
    model=YOLO(WEIGHT)
    if model.names[0]!='person':raise ValueError('class 0 is not person')
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True,parents=True)
    complete=[]
    counts=Counter()
    for path,pack,rows,selected,index in plans():
        file=DEST/(path.stem+'.json')
        key=dict(code=sha(__file__),model=PIN,source=pack['sha256'],index=index,version=__version__,size=768)
        if not file.exists():
            start=time.monotonic()
            result=detect(model,path,pack,rows,selected,device)
            dump(file,dict(key=key,frames=result,diagnostic_only=True,seconds=time.monotonic()-start,
                           device=str(device),peak_bytes=torch.cuda.max_memory_allocated() if device==0 else None))
        data=read(file)
        if data['key']!=key or [r['frame'] for r in data['frames']]!=sorted(selected):
            raise ValueError('stale or incomplete detections')
        num=sum(bool(r['detections']) for r in data['frames'])
        counts.update(frames=len(selected),with_person=num,windows=len(pack['windows']))
        complete.append(dict(clip=path.stem,digest=sha(file),seconds=data['seconds'],peak_bytes=data['peak_bytes']))
        print(path.stem,len(selected),num,round(data['seconds'],2),flush=True)
        dump(DEST/'report.json',dict(diagnostic_only=True,approved_frames=0,blind=0,clips=len(complete),
             counts=counts,rows=complete,model=PIN,source_groups=1))


if __name__=='__main__':main()
