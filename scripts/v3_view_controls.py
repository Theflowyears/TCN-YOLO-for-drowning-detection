"""Fixed E35 controls on publisher person annotations. No behavior or blind claims."""
from collections import Counter
import gc
import hashlib
import zipfile
import cv2
import numpy as np
import torch

from v3_view_filter import DIR,BRANCHES,screen,CFG,read,write,sha,Path,O
from v3_crane_audit import TILES,iou
from v3_mot_tracking import OUT as SEA,DEST
from v3_underwater import D,LABELS
from drone_rescue.inference.joint import predict_tiled,predict_detections


def profile(dets,truth):
    people=[x for x in dets if x[2]==0]
    kept=screen(people)
    def match(ds,t):
        return any(iou(b,t)>=.30 for b,_,_ in ds)
    return Counter(frames=1,people=len(truth),boxes=len(people),removed=len(people)-len(kept),
                   matched=sum(match(people,t) for t in truth),
                   lost=sum(match(people,t) and not match(kept,t) for t in truth),
                   removed_localized=sum(any(iou(b,t)>=.30 for t in truth)
                                         for b,c,k in people if [b,c,k] not in kept))


def sea(cfg):
    pilot=read(DEST/'pilot.json')
    base=read(SEA/'report.json')
    large=SEA/'resolution960'
    if (base['manifest']!=sha(DEST/'pilot.json') or read(SEA/'verified.json')['source']!=sha(SEA/'report.json')
            or read(large/'verified.json')['source']!=sha(large/'progress.json')):
        raise ValueError('unverified pilot')
    pins={(r['uid'],r['branch']):r['digest'] for r in read(large/'progress.json')['rows']}
    result={}
    for size,folder in [(640,SEA),(960,large)]:
        for branch in BRANCHES:
            counts=Counter()
            for clip in pilot['clips']:
                uid=str(clip['video'])
                path=folder/f'{uid}_{branch}.json'
                pin=pins[uid,branch] if size==960 else base['clips'][uid]['arms'][branch]['digest']
                if sha(path)!=pin:
                    raise ValueError('detector cache changed')
                d=read(path)
                key=d['key'] if size==640 else d['key']['profile']
                if key['detector']!=cfg[branch]['detector']['sha256']:
                    raise ValueError('wrong detector')
                for frame,row in zip(clip['frames'][::3],d['rows'],strict=True):
                    if frame['id']!=row['id']:
                        raise ValueError('frame mismatch')
                    counts.update(profile([[x['box'],x['c'],x['cls']] for x in row['detections']],
                                          list(frame['people'].values())))
            result[f'{size}_{branch}']=dict(counts)
    return result


def mob(cfg):
    directory=O/'detector/mob_keyframes/geometry'
    report=read(directory/'report.json')
    scores={}
    for name,branch in [('yolo26m','motion'),('yolov8m','semantic')]:
        counts=Counter()
        for filename,pin in report['files'].items():
            if not filename.startswith(name+'_current_'):
                continue
            path=directory/filename
            if sha(path)!=pin:
                raise ValueError('MOB clip changed')
            d=read(path)
            if d['key']['weights']!=cfg[branch]['detector']['sha256']:
                raise ValueError('MOB detector changed')
            run=d['runs']['tiled640']
            for row in run['detections']:
                dets=[[x['box'],x['confidence'],0] for x in row['detections']]
                counts['frames']+=1
                counts['removed']+=len(dets)-len(screen(dets))
                counts['boxes']+=len(dets)
            counts.update(run['counts'])
        if counts['frames']!=112:
            raise ValueError('incomplete MOB comparison')
        scores[branch]=dict(counts)
    return scores


def select(archive):
    if archive.read('datasets/labels/train/classes.txt').decode().splitlines()!=LABELS:
        raise ValueError('class order')
    pools={n:[] for n in LABELS}
    for path in archive.namelist():
        if not path.startswith('datasets/labels/train/frame_') or not path.endswith('.txt'):
            continue
        c,x,y,w,h=map(float,archive.read(path).split())
        b=[max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)]
        pools[LABELS[int(c)]].append((max(iou(t,b) for t in TILES),path,b))
    for name,rows in pools.items():
        if len(rows)<32:
            raise ValueError('incomplete train labels')
        for overlap,path,b in sorted(rows,reverse=True)[:32]:
            yield dict(category=name,overlap=overlap,truth=b,image=path.replace('/labels/','/images/')[:-4]+'.jpg')


def run():
    from ultralytics import YOLO
    cfg=read(CFG)
    source=read(D/'source.json')
    path=D/source['file']
    with path.open('rb') as fp:
        if source['license']!='cc-by-4.0' or hashlib.file_digest(fp,'md5').hexdigest()!=source['md5']:
            raise ValueError('archive changed')
    plan=dict(diagnostic_only=True,approved_frames=0,blind=0,selected=False,code=sha(Path(__file__)),
              parent=sha(DIR/'plan.json'),config=sha(CFG),archive=sha(path),doi=source['doi'],
              selection='32 train frames per class with highest publisher box overlap to any tiled view',
              sea=sea(cfg),mob=mob(cfg))
    print(plan['sea'],plan['mob'],flush=True)
    results={}
    with zipfile.ZipFile(path) as z:
        cohort=list(select(z))
        for branch in BRANCHES:
            w=cfg[branch]['detector']
            if sha(Path(w['path']))!=w['sha256']:
                raise ValueError('weights changed')
            net=YOLO(w['path'])
            def views(images):
                return predict_detections(net,images,confidence=.06,imgsz=640,device='cuda:0')
            rows=[]
            counts=Counter()
            for r in cohort:
                raw=z.read(r['image'])
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                ds,=predict_tiled(views,[image],grid=2)
                dets=[[list(d.bbox),d.confidence,d.class_id] for d in ds]
                counts.update(profile(dets,[r['truth']]))
                rows.append(dict(r,sha256=hashlib.sha256(raw).hexdigest(),detections=dets))
            results[branch]=dict(counts=dict(counts),rows=rows)
            print(branch,counts,flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()
    write(DIR/'controls.json',dict(plan,underwater=results))


if __name__=='__main__':
    run()
