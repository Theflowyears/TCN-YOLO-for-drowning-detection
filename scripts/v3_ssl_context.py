"""Rebuild boundary motion only from two preceding, already allocated observations."""
from collections import defaultdict,Counter
from pathlib import Path
import cv2
import torch
from run_v3 import O,read,sha
from v3_pair import features,motion_patch,iou
from v3_sources import dump

P=O/'pretraining'
BASE=P/'E23i'
OUT=P/'E23j'


def windows():
    evidence=read(BASE/'verified.json')
    if evidence['summary']!=sha(BASE/'summary.json') or evidence['verified']!=15:
        raise ValueError('E23i not verified')
    records=defaultdict(dict)
    for i,r in enumerate(read(BASE/'summary.json')['trials'][0]['folds']):
        path=BASE/'42'/f'fold{i}.pt'
        if sha(path)!=r['input_sha256']:raise ValueError('changed training partition')
        pack=torch.load(path,weights_only=True)
        for source,g,t,f,x in zip(*(pack[k] for k in ('sources','clips','track_ids','frames','features')),strict=True):
            bucket=records[g.split(':')[1]]
            key=(str(t),tuple(f))
            h,raw=bucket.setdefault(key,(source,x))
            if h!=source or not torch.equal(raw,x):raise ValueError('changed trajectory across folds')
    return records


def match(uid,requested):
    found={}
    paths=[P/d/(uid+'.pt') for d in ('dvids_new','dvids_extra','rescue_next','rescue_surf','concurrent/rescue_pool')]
    for path in paths:
        if not path.exists():continue
        data=torch.load(path,weights_only=True)
        for w in data.get('windows',data.get('new',[])):
            key=(str(w['track']),tuple(w['frames']))
            if key not in requested:continue
            h,x=requested[key]
            if not torch.equal(w['x'],x):raise ValueError('raw features changed')
            if key in found or w['view']!='surface':raise ValueError('duplicate or incorrect view')
            found[key]=w
    if found.keys()!=requested.keys():raise ValueError('unresolved track '+uid)
    return sorted(found.values(),key=lambda w:w['frames'][0])


def continuous(prev,w,fps):
    if prev is None or prev['track']!=w['track']:return False
    last=prev['frames'][-1]
    step=round(last*10/fps)
    return (round(step*fps/10)==last and round((step+1)*fps/10)==w['frames'][0]
            and .05<=w['times'][0]-prev['times'][-1]<=.15
            and iou(prev['boxes'][-1],w['boxes'][0])>=.30)


def rebuild(cap,prev,w):
    frames,boxes,times=[prev[k][-2:]+w[k][:2] for k in ('frames','boxes','times')]
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,frames[0]):raise ValueError('seek failed')
    slots=[]
    thumbs=[]
    for f in range(frames[0],frames[-1]+1):
        if not cap.grab():raise ValueError('decode failed')
        if f not in frames:continue
        ok,im=cap.retrieve()
        j=len(slots)
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-times[j])>.001:
            raise ValueError('wrong frame')
        thumbs.append(cv2.cvtColor(cv2.resize(im,(48,32)),cv2.COLOR_BGR2GRAY))
        slots.append((times[j],boxes[j],motion_patch(im,boxes[j])))
    if cv2.absdiff(thumbs[1],thumbs[2]).mean()>32:return None
    x,mask=features(slots)
    control,_=features(slots[2:])
    torch.testing.assert_close(control,w['x'][:2],rtol=0,atol=1e-6)
    torch.testing.assert_close(x[:2,:8],prev['x'][-2:,:8],rtol=0,atol=1e-6)
    if not mask.all() or not torch.isfinite(x).all():raise ValueError('bad descriptors')
    torch.testing.assert_close(x[3,:27],control[1,:27],rtol=0,atol=1e-6)
    torch.testing.assert_close(x[3,28:],control[1,28:],rtol=0,atol=1e-6)
    return x[2:]


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    records=windows()
    sources=defaultdict(list)
    for m in (O/'acquisition').rglob('*.mp4'):
        if m.stem in records:sources[m.stem].append(m)
    fixes=[]
    counts=Counter()
    for uid,bucket in sorted(records.items()):
        paths=sources[uid]
        if len(paths)!=1:raise ValueError('expected one recording '+uid)
        path=paths[0]
        clips=match(uid,bucket)
        cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
            if fps<10:raise ValueError('wrong clock')
            last={}
            checked=False
            for w in clips:
                counts['windows']+=1
                t=w['track']
                previous=last.get(t)
                last[t]=w
                if not continuous(previous,w,fps):continue
                if not checked:
                    h=sha(path)
                    if any(h!=source for source,_ in bucket.values()):raise ValueError('wrong source')
                    checked=True
                x=rebuild(cap,previous,w)
                if x is None:
                    counts['cuts']+=1
                    continue
                fixes.append(dict(source=h,uid=uid,track=t,frames=w['frames'],context=previous['frames'][-2:],
                                  values=x.tolist(),delta=float((x-w['x'][:2]).abs().max())))
                counts['recovered']+=1
        finally:cap.release()
        print(uid,counts,flush=True)
    result=dict(code=sha(__file__),parent=sha(BASE/'verified.json'),diagnostic_only=True,
                approved_frames=0,blind=0,counts=counts,changes=fixes)
    dest=OUT/'context.json'
    if dest.exists() and result!=read(dest):raise ValueError('context drift')
    dump(dest,result)


if __name__=='__main__':run()
