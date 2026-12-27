"""Paired tiny-swimmer proposal diagnostic. Mirror training images only, no new labels or training."""
from collections import defaultdict,Counter
from pathlib import Path
import json
import cv2,numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from v3_infer import O,CFG,read,sha
from v3_sources import dump,ROOT
from v3_sources_sea import parse,REV
from drone_rescue.inference.joint import predict_tiled,predict_detections
from drone_rescue.tracking.geometry import iou


def sample(rows):
    by=defaultdict(list)
    for r in rows:
        flight=(r.get('flight') or {}).get('source') or ''
        if (r['screening']=='pending_review' and r['publisher_split']=='train' and r['swimmers']>0
                and Path(flight).suffix.lower() in ('.mp4','.mov') and r['version']==REV):
            by[flight].append(r)
    for flight,items in sorted(by.items()):
        yield from sorted(items,key=lambda r:r['sha256'])[:4]


def hits(truth,pred,threshold):
    if not pred:return set()
    overlap=np.array([[iou(a,b) for b in pred] for a in truth])
    ii,jj=linear_sum_assignment(np.where(overlap>=threshold,1-overlap,1e6))
    return {int(i) for i,j in zip(ii,jj) if overlap[i,j]>=threshold}


def main():
    index=O/'acquisition/sea/screened.jsonl'
    weight=read(CFG)['motion']['detector']
    if sha(weight['path'])!=weight['sha256']:raise ValueError('wrong detector')
    model=YOLO(weight['path'])
    records=[]
    total=Counter()
    for r in sample(map(json.loads,index.read_text().splitlines())):
        p=ROOT/r['path']
        label=p.with_suffix('.txt')
        if sha(p)!=r['sha256'] or sha(label)!=r['label_sha256']:raise ValueError('image or annotation mismatch')
        truth=[(x-w/2,y-h/2,x+w/2,y+h/2) for k,x,y,w,h in parse(label.read_bytes()) if k==0]
        if len(truth)!=r['swimmers']:raise ValueError('swimmer count mismatch')
        im=cv2.imread(str(p))
        raw=[]
        def detect(views):
            if not raw:raw.extend(predict_detections(model,views,confidence=.06,imgsz=640,device='cuda:0'))
            return raw
        boxes=[[d.bbox for d in predict_tiled(detect,[im],guard_seams=flag)[0]
                if d.class_id==0 and d.confidence>=.18] for flag in (False,True)]
        c=Counter(targets=len(truth),baseline_boxes=len(boxes[0]),guard_boxes=len(boxes[1]))
        for level in (30,50):
            a,b=[hits(truth,x,level/100) for x in boxes]
            c.update({f'baseline{level}':len(a),f'guard{level}':len(b),f'lost{level}':len(a-b),f'gained{level}':len(b-a)})
        total.update(c)
        records.append(dict(source=r['flight']['source'],image=r['sha256'],counts=c))
        if len(records)%10==0:print(len(records),total,flush=True)
    if not records:raise ValueError('empty image sample')
    result=dict(diagnostic_only=True,blind=0,supervised=0,code=sha(__file__),joint=sha('src/drone_rescue/inference/joint.py'),
                index=sha(index),detector=weight['sha256'],images=len(records),sources=len({r['source'] for r in records}),
                counts=total,rows=records)
    dump(O/'evaluation/seams/small.json',result)
    print(total)


if __name__=='__main__':main()
