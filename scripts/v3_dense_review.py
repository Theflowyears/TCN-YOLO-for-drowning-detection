"""Exhaustively cross-check quarantined tracks. No behavior labels or review mutations."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import cv2
import torch
from v3_auto_review import prepare, rows, R, OUT, WEIGHT, read, sha
from v3_pair import align, iou
from v3_mob_pairs import Detection, V3TrackManager
from v3_sources import dump

DEST = OUT/'dense'


def associate(targets, active, raw):
    matches = align([dict(gt=b) for b in targets.values()],active)
    result = {}
    for (key,box),hit in zip(targets.items(),matches,strict=True):
        overlap = max((iou(box,b) for b in raw),default=0.)
        if hit and not hit['ambiguous']:
            reason = 'matched'
        elif any(iou(box,a['box'])>=.30 for a in active):
            reason = 'competition'
        elif overlap>=.30:
            reason = 'untracked'
        else:
            reason = 'no_overlap'
        result[key] = dict(reason=reason,overlap=overlap,
                           detection=hit if reason=='matched' else None)
    return result


def screen(video, frames, model, fps):
    cap = cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    tracker = V3TrackManager(fps,'K5')
    observations = defaultdict(list)
    batch = []
    def flush():
        if not batch:
            return
        preds = model.predict([im for _,im in batch],imgsz=640,device='cpu',conf=.06,classes=[0],verbose=False)
        for (f,im),p in zip(batch,preds,strict=True):
            boxes = p.boxes.xyxyn.tolist()
            det = [Detection(0,tuple(b),s) for b,s in zip(boxes,p.boxes.conf.tolist(),strict=True)]
            tracks = tracker.update([d for d in det if d.confidence>=.18],f,frame=im,
                        low_confidence=[d for d in det if d.confidence<.18],timestamp=f/fps)
            live = [dict(track_id=t.track_id,box=t.bbox,ambiguous=t.ambiguous,confidence=t.last_confidence)
                    for t in tracks if t.last_index==f]
            for key,r in associate(frames[f],live,boxes).items():
                observations[key].append(dict(frame=f,**r))
            tracker.clear_finished()
        batch.clear()
    try:
        if not cap.isOpened() or abs(cap.get(5)-fps)>1e-5:
            raise ValueError('different frame rate')
        last = -1
        for f in sorted(frames):
            if f-last>60:
                if not cap.set(1,f):
                    raise ValueError('seek failed')
            else:
                for _ in range(last+1,f):
                    if not cap.grab():
                        raise ValueError('truncated recording')
            ok,im = cap.read()
            if not ok or abs(cap.get(1)-f-1)>.5 or abs(cap.get(0)/1000-f/fps)>.05:
                raise ValueError('timestamp mismatch '+str(f))
            last = f
            batch.append((f,im))
            if len(batch)==4:
                flush()
        flush()
    finally:
        cap.release()
    return observations


def classify(records,fps):
    owners = defaultdict(set)
    for k,seq in records.items():
        for r in seq:
            if r['detection']:
                owners[r['detection']['track_id']].add(k)
    for k,seq in records.items():
        hits = [r for r in seq if r['detection']]
        ids = [r['detection']['track_id'] for r in hits]
        shared = [i for i in set(ids) if len(owners[i])>1]
        switches = sum(a!=b for a,b in zip(ids,ids[1:]))
        gaps = sum((b['frame']-a['frame'])/fps>.4+1e-8 for a,b in zip(hits,hits[1:]))
        counts = Counter(r['reason'] for r in seq)
        if shared:
            reason = 'shared_prediction'
        elif counts['competition']:
            reason = 'competition'
        elif switches:
            reason = 'split_prediction'
        elif gaps:
            reason = 'interrupted'
        elif len(hits)<3:
            reason = 'insufficient'
        elif len(hits)<len(seq):
            reason = 'partial'
        else:
            reason = 'complete'
        yield dict(track=k,observations=len(seq),counts=counts,reason=reason,
                   switches=switches,gaps=gaps,shared=sorted(shared))


def run():
    from ultralytics import YOLO,__version__
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    DEST.mkdir(exist_ok=True,parents=True)
    sources,jobs,excluded = prepare()
    tracks = {r['id']:r for r in rows('tracks') if r['origin']=='auto'}
    queue = defaultdict(lambda:defaultdict(dict))
    for r in rows('frames'):
        k = r['track']
        if k not in tracks or k in excluded:
            continue
        h = tracks[k]['source_sha256']
        f = r['frame']
        if h not in jobs or k in queue[h][f] or abs(f/sources[h]['fps']-r['seconds'])>.001:
            raise ValueError('wrong registry clock or repeated target')
        queue[h][f][k] = json.loads(r['box'])
    pin = sha(WEIGHT)
    if pin!=read('configs/dual_v3.json')['motion']['review']['sha256']:
        raise ValueError('detector changed')
    deps = {str(p):sha(p) for p in (__file__,'scripts/v3_auto_review.py','scripts/v3_pair.py',
            'src/drone_rescue/tracking/v3.py','src/drone_rescue/tracking/geometry.py',
            'src/drone_rescue/tracking/tracker.py',R/'frames.jsonl',R/'tracks.jsonl',R/'sources.jsonl',R/'identity_trace.jsonl')}
    model = None
    seen = {}
    results = [dict(track=k,reason=v,observations=0,counts={}) for k,v in excluded.items() if k in tracks]
    for h,frames in sorted(queue.items(),key=lambda item:len(item[1])):
        video = Path(sources[h]['path'])
        fps = sources[h]['fps']
        if sha(video)!=h:
            raise ValueError('source changed')
        path = DEST/(h+'.json')
        key = dict(code=deps,version=__version__,model=pin,source=h,fps=fps)
        if not path.exists():
            if model is None:
                model = YOLO(str(WEIGHT))
            obs = screen(video,frames,model,fps)
            dump(path,dict(key=key,observations=obs))
        data = read(path)
        if data['key']!=key:
            raise ValueError('stale dense evidence')
        obs = data['observations']
        if sorted((k,r['frame']) for k,seq in obs.items() for r in seq)!=sorted((k,f) for f,row in frames.items() for k in row):
            raise ValueError('incomplete evidence')
        seen[h] = sha(path)
        results.extend(classify(obs,fps))
        total = Counter()
        for r in results:
            total.update(r['counts'])
        report = dict(diagnostic_only=True,approved_frames=0,blind=0,tracks=len(results),expected=len(tracks),
                      sources=len(seen),files=seen,counts=total,states=Counter(r['reason'] for r in results),
                      rows=results,limitation='Sampled registry frames only. Geometry agreement does not establish roles or identity truth.')
        print(video.name,len(results),total,flush=True)
        dump(DEST/'progress.json',report)
    if Counter(r['track'] for r in results)!=Counter(tracks.keys()):
        raise ValueError('missing candidates')
    dump(DEST/'report.json',report)


if __name__=='__main__':
    run()
