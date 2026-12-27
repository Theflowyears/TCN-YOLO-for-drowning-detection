"""Independent localization screening for concurrent water windows, without role labels."""
from collections import Counter, defaultdict
from pathlib import Path
import torch
from v3_concurrent_water import DEST, ROOT, source, read, dump, sha, summarize, stats, cache_key
from v3_surf_person import MODEL, REVIEW, support, iou


def review(path, frames, model):
    import cv2
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    people={}
    batch={}
    last=max(frames)
    try:
        for f in range(last+1):
            if not cap.grab():raise ValueError('short recording')
            if f not in frames:continue
            ok,image=cap.retrieve()
            if not ok:raise ValueError('failed decode')
            batch[str(f)]=image
            if len(batch)==4 or f==last:
                preds=model.predict(list(batch.values()),classes=[0],conf=.25,imgsz=640,device=0,verbose=False)
                people.update({k:p.boxes.xyxyn.tolist() for k,p in zip(batch,preds,strict=True)})
                batch.clear()
    finally:
        cap.release()
    return people


def assess(windows, observations, people):
    live = {r['frame']:r['boxes'] for r in observations}
    owners = defaultdict(set)
    for f, boxes in live.items():
        if str(f) not in people:
            continue
        for track, box in boxes.items():
            for i, person in enumerate(people[str(f)]):
                if iou(box,person) >= .30:
                    owners[f,i].add(track)
    result = []
    for w in windows:
        votes = collisions = ambiguous = 0
        for f,b in zip(w['frames'], w['boxes'], strict=True):
            if live[f][w['track']] != b:
                raise ValueError('wrong target')
            det = people[str(f)]
            hit = support(b,det)
            if hit is None:
                ambiguous += int(sum(iou(b,p)>=.30 for p in det)>1)
            elif len(owners[f,hit]) != 1:
                collisions += 1
            else:
                votes += 1
        result.append(dict(frames=w['frames'],track=w['track'],votes=votes,ambiguous=ambiguous,
                           collisions=collisions,eligible=votes>=12 and not ambiguous and not collisions))
    return result


def run(batch):
    from ultralytics import YOLO
    import cv2
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    folder=DEST/batch
    out=folder/'person_cuda'
    out.mkdir(exist_ok=True)
    ctx=folder/'water/report.json'
    water=read(ctx)
    if sha(MODEL)!=REVIEW or water['code']!=sha(Path(__file__).with_name('v3_concurrent_water.py')):
        raise ValueError('changed model or context code')
    model=YOLO(MODEL)
    records=[]
    total=Counter()
    if [p.stem for p in sorted(folder.glob('*.pt'))]!=[r['uid'] for r in water['rows']]:
        raise ValueError('incomplete water screening')
    for r in water['rows']:
        uid=r['uid']
        row,meta,audit=source(batch,uid)
        path=folder/(uid+'.pt')
        crop=folder/'water'/(uid+'.json')
        saved=read(crop)
        key=cache_key(dict(code=water['code'],input=r['input']))
        if sha(path)!=r['input'] or sha(crop)!=r['cache'] or saved['key']!=key:
            raise ValueError('changed window or crop cache')
        data=torch.load(path,weights_only=True)
        if (data['key']['source'],data['key']['metadata'],data['key']['audit'])!=(row['sha256'],meta,audit):
            raise ValueError('source mismatch')
        labels=summarize(data,saved['rows'])
        arms={}
        for arm,c in labels.items():
            stats(data,arm)
            if c!=r[arm]:raise ValueError('context mismatch')
            arms[arm]=[w for w,l in zip(data[arm],c['records'],strict=True) if l['context']=='consistent_water']
        frames={f for windows in arms.values() for w in windows for f in w['frames']}
        cache=out/(uid+'.json')
        identity=dict(source=row['sha256'],model=REVIEW,review=sha(__file__),device='cuda:0')
        if not cache.exists():
            dump(cache,dict(key=identity,people=review(ROOT/row['path'],frames,model) if frames else {}))
        checked=read(cache)
        if checked['key']!=identity or set(checked['people'])!=set(map(str,frames)):
            raise ValueError('incomplete detector review')
        rec=dict(uid=uid,cache=sha(cache))
        for arm,windows in arms.items():
            rec[arm]=assess(windows,data['observations'],checked['people'])
            valid=[w for w in rec[arm] if w['eligible']]
            total[arm+'_windows']+=len(valid)
            total[arm+'_frames']+=len({f for w in valid for f in w['frames']})
        records.append(rec)
        print(uid,len(frames),total,flush=True)
    dump(out/'report.json',dict(code=sha(__file__),context=sha(ctx),rows=records,totals=total,
                                diagnostic_only=True,approved_frames=0,blind=0))


if __name__=='__main__':
    import sys
    run('rescue_pool' if '--pool' in sys.argv else 'rescue_surf')
