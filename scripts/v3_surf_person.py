"""Third-detector localization audit. This does not infer action, actor identity or event truth."""
from collections import Counter
from pathlib import Path
import cv2
import torch
from v3_surf_medium import BASE,DEST,SOURCE,ROOT,sha,dump,read,validate,compare,original,PIN,cache_key
from drone_rescue.tracking.geometry import iou

MODEL=ROOT/'weights/pretrained/yolo11m.pt'
REVIEW='d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95'
OUT=DEST/'person_review'


def load(folder,row):
    uid=row['uid']
    path=folder/(uid+'.pt')
    ctx=folder/(uid+'.json')
    if sha(path)!=row['digest'] or sha(ctx)!=row.get('context',row.get('context_digest')):
        raise ValueError('changed windows')
    data=torch.load(path,weights_only=True)
    windows=sorted(data['windows'],key=lambda w:w['frames'][0])
    labels=read(ctx)
    if folder==DEST and (labels['key']!=cache_key(dict(uid=uid,digest=row['digest']))
            or data['key']['source']!=row['sha256'] or data['key']['dependencies'][1]!=PIN):
        raise ValueError('stale detector inputs')
    validate(labels['rows'],windows)
    return [w for w,c in zip(windows,labels['rows'],strict=True) if c['context']=='consistent_water']


def boxes(windows):
    return {f:b for w in windows for f,b in zip(w['frames'],w['boxes'],strict=True)}


def review(path,indices,model):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    results={}
    try:
        for f in range(max(indices)+1):
            if not cap.grab():raise ValueError('short video')
            if f not in indices:continue
            ok,img=cap.retrieve()
            if not ok:raise ValueError('decode failed')
            pred=model.predict(img,classes=[0],conf=.25,imgsz=640,device='cpu',verbose=False)[0]
            results[str(f)]=pred.boxes.xyxyn.tolist()
    finally:cap.release()
    return results


def support(box,people):
    hits=[i for i,b in enumerate(people) if iou(box,b)>=.30]
    return hits[0] if len(hits)==1 else None


def assess(windows,other,people):
    rows=[]
    for w in windows:
        scores=Counter()
        for f,b in zip(w['frames'],w['boxes'],strict=True):
            detections=people[str(f)]
            hit=support(b,detections)
            scores['supported']+=int(hit is not None)
            scores['ambiguous']+=int(sum(iou(b,d)>=.30 for d in detections)>1)
            if f in other:
                same=support(other[f],detections)
                scores['shared']+=1
                scores['disagree']+=int(iou(b,other[f])<.30 or
                                         (hit is not None and same is not None and hit!=same))
        eligible=(scores['supported']>=12 and not scores['ambiguous'] and not scores['disagree'])
        rows.append(dict(track=w['track'],frames=w['frames'],supported_window=eligible,**scores))
    return rows


def run():
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    source=DEST/'report.json'
    report=read(source)
    base=read(BASE/'report.json')
    audit=read(SOURCE/'audit.json')
    if (sha(MODEL)!=REVIEW or report['model']!=PIN or report['code']!=sha(Path(__file__).with_name('v3_surf_medium.py'))
        or report['audit']!=sha(SOURCE/'audit.json') or report['control']!=sha(BASE/'report.json')
        or report['expected']!=report['clips'] or report['clips']!=len(report['rows'])
        or [r['uid'] for r in report['rows']]!=audit['candidates'] or set(audit['flagged'])&set(audit['candidates'])):
        raise ValueError('incomplete source comparison')
    model=YOLO(MODEL)
    records=[]
    total=Counter()
    checked=Counter()
    for a,b in zip(base['rows'],report['rows'],strict=True):
        uid=a['uid']
        original(a)
        left,right=load(BASE,a),load(DEST,b)
        x,y=boxes(left),boxes(right)
        path=SOURCE/(uid+'.mp4')
        change=compare(set(x),set(y))
        if (uid!=b['uid'] or a['sha256']!=b['sha256'] or change!=b['change']
            or sha(path)!=a['sha256'] or sha(path.with_suffix('.json'))!=a['metadata']):
            raise ValueError('source drift')
        total.update(change)
        if not x and not y:continue
        cache=OUT/(uid+'.json')
        key=dict(source=a['sha256'],model=REVIEW,code=sha(__file__),old=a['digest'],new=b['digest'])
        indices=set(x)|set(y)
        if not cache.exists():dump(cache,dict(key=key,people=review(path,indices,model)))
        saved=read(cache)
        if saved['key']!=key or set(saved['people'])!=set(map(str,indices)):
            raise ValueError('wrong review coverage')
        arms=[assess(left,y,saved['people']),assess(right,x,saved['people'])]
        accepted=[{f for w in arm if w['supported_window'] for f in w['frames']} for arm in arms]
        delta=compare(*accepted)
        checked.update(delta)
        records.append(dict(uid=uid,cache=sha(cache),old=arms[0],new=arms[1],change=delta))
        print(uid,change,delta,flush=True)
    if total!=report['changes']:raise ValueError('frame accounting mismatch')
    dump(OUT/'report.json',dict(diagnostic_only=True,approved_frames=0,blind=0,model=REVIEW,code=sha(__file__),
         source=sha(source),raw=total,checked=checked,rows=records))
    print(total,checked)


if __name__=='__main__':
    run()
