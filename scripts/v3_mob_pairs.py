"""Paired diagnostic on non-overlapping annotated 16-slot MOBDrone train windows.
Each window starts cold for both trackers. No inferred role or event label.
"""
from collections import Counter
import argparse
import time
import cv2
import torch
import v3_mob_detect as detector
from v3_mob_detect import DEST, V, PIN, read, sha, plans, images
from v3_pair import align, features, motion_patch
from v3_track_eval import Metrics, summary, V3TrackManager, Detection, iou
from v3_sources import dump

OUT=V/'paired/mob_person'
STAGES=('K0','K5')


def usable(ids,times):
    """Keep true holes. A track split or >400ms gap cannot join one TCN history."""
    hits=[i for i,k in enumerate(ids) if k is not None]
    if not hits:return 'missed'
    if len({ids[i] for i in hits})>1:return 'split'
    if any(times[b]-times[a]>.400001 for a,b in zip(hits,hits[1:])):return 'interrupted'
    if len(hits)<3:return 'short'
    if hits[-1]!=len(ids)-1:return 'missing_endpoint'
    return 'paired'


def observe(tracker,metric,truth,dets,index,stamp,im):
    active=tracker.update([d for d in dets if d.confidence>=.18],index,frame=im,
        low_confidence=[d for d in dets if .06<=d.confidence<.18],timestamp=stamp)
    hits=[t for t in active if t.last_index==index]
    metric.update(truth,hits)
    metric.c['camera']+=int(tracker.camera['applied'])
    metric.c['duplicates']+=tracker.duplicates
    metric.c['deferred']+=len(tracker.unassigned_boxes)
    tracker.clear_finished()
    matches=align([dict(gt=g['box']) for g in truth],
                  [dict(box=t.bbox,track_id=t.track_id,ambiguous=t.ambiguous) for t in hits])
    return {g['id']:d for g,d in zip(truth,matches,strict=True) if d and not d['ambiguous']}


def window(w,rows,batch,fps):
    trackers={k:V3TrackManager(fps,k) for k in STAGES}
    stats={k:Metrics() for k in STAGES}
    slots={k:[] for k in STAGES}
    ids={k:[] for k in STAGES}
    owners={k:{} for k in STAGES}
    mixed={k:set() for k in STAGES}
    times=[]
    manual=[]
    raw=[]
    for (f,t,im,record),box in zip(batch,w['boxes'],strict=True):
        if (f!=w['frames'][len(times)] or f!=record['frame'] or abs(t-record['time'])>1e-6 or
            (times and not .05<=t-times[-1]<=.15)):raise ValueError('clock mismatch')
        times.append(t)
        truth=[dict(id=k,box=b) for k,b in rows[f][2].items()]
        dets=[Detection(0,tuple(d['box']),d['confidence']) for d in record['detections']]
        raw.append(max((d.confidence for d in dets if iou(box,d.bbox)>=.3),default=0.))
        manual.append((t,box,motion_patch(im,box)))
        for k in STAGES:
            matches=observe(trackers[k],stats[k],truth,dets,f,t,im)
            for person,d in matches.items():
                key=d['track_id']
                if owners[k].setdefault(key,person)!=person:mixed[k].add(key)
            d=matches.get(w['track'])
            patch=motion_patch(im,d['box']) if d else None
            ids[k].append(d['track_id'] if patch is not None else None)
            slots[k].append((t,d['box'],patch) if patch is not None else None)
    if len(times)!=16 or any(p is None for _,_,p in manual):raise ValueError('incomplete annotation')
    gt,mask=features(manual)
    if not mask.all() or not torch.isfinite(gt).all():raise ValueError('bad reference motion')
    result=dict(track=w['track'],frames=w['frames'],times=times,boxes=w['boxes'],manual=gt,raw=raw)
    for k in STAGES:
        reason='mixed_person' if mixed[k].intersection(ids[k]) else usable(ids[k],times)
        info=dict(reason=reason,tracks=ids[k],counts=dict(stats[k].counts()),
                  boxes=[s[1] if s else None for s in slots[k]])
        if reason=='paired':
            x,m=features(slots[k])
            if not torch.isfinite(x).all() or x[~m].count_nonzero():raise ValueError('invalid motion')
            info.update(x=x,mask=m)
        result[k]=info
    return result


def process(path,pack,rows,selected,records):
    batch=[]
    windows=[]
    for (f,t,im),rec in zip(images(path,pack,rows,selected),records,strict=True):
        if selected[f]!=len(windows):raise ValueError('out of order window')
        batch.append((f,t,im,rec))
        if len(batch)==16:
            windows.append(window(pack['windows'][len(windows)],rows,batch,pack['fps']))
            batch.clear()
    if batch or len(windows)!=len(pack['windows']):raise ValueError('missing slots')
    return windows


def totals(windows):
    result=dict(windows=len(windows),frames=len(windows)*16,
                raw_matches=sum(c>0 for w in windows for c in w['raw']),
                strong=sum(c>=.18 for w in windows for c in w['raw']),
                detector_missed_windows=sum(not any(w['raw']) for w in windows))
    for k in STAGES:
        counts=Counter()
        reasons=Counter()
        n=0
        for w in windows:
            r=w[k]
            counts.update(r['counts'])
            reasons[r['reason']]+=1
            if r['reason']=='paired':n+=int(r['mask'].sum())
        result[k]=dict(summary(counts,partial=True),reasons=reasons,paired_observations=n,
                       tracked_frames=sum(i is not None for w in windows for i in w[k]['tracks']))
    return result


def run(follow):
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    deps={str(p):sha(p) for p in (__file__,'scripts/v3_pair.py','scripts/v3_track_eval.py',
        'src/drone_rescue/tracking/v3.py','src/drone_rescue/tracking/tracker.py',
        'src/drone_rescue/tracking/geometry.py','src/drone_rescue/temporal/motion.py',
        'src/drone_rescue/temporal/kinematics.py')}
    files=[]
    all_windows=[]
    for path,pack,rows,selected,index in plans():
        clip=path.stem
        cache=DEST/(clip+'.json')
        deadline=time.monotonic()+900
        while True:
            report=read(DEST/'report.json')
            found=[r for r in report['rows'] if r['clip']==clip]
            if found:break
            if not follow or time.monotonic()>deadline:return
            time.sleep(5)
        if len(found)!=1 or sha(cache)!=found[0]['digest']:raise ValueError('detection cache changed')
        preds=read(cache)
        key=dict(source=pack['sha256'],index=index,model=PIN,code=sha(detector.__file__))
        if any(preds['key'][k]!=v for k,v in key.items()):raise ValueError('wrong detector provenance')
        key.update(detections=found[0]['digest'],dependencies=deps)
        output=OUT/(clip+'.pt')
        if not output.exists():
            windows=process(path,pack,rows,selected,preds['frames'])
            torch.save(dict(diagnostic_only=True,key=key,windows=windows),output.with_suffix('.tmp'))
            output.with_suffix('.tmp').rename(output)
        data=torch.load(output,weights_only=True)
        if data['key']!=key or not data['diagnostic_only']:raise ValueError('stale paired tracks')
        ws=data['windows']
        if [f for w in ws for f in w['frames']]!=sorted(selected):raise ValueError('lost evaluation frames')
        all_windows.extend(ws)
        files.append(dict(clip=clip,sha256=sha(output),source=pack['sha256'],counts=totals(ws)))
        result=totals(all_windows)
        dump(OUT/'report.json',dict(diagnostic_only=True,blind=0,approved_frames=0,clips=len(files),rows=files,
            source_groups=1,detector=PIN,counts=result,limitation='MOBDrone train only, visible IDs only, cold start per 16 slots; detector upstream exposure unknown.'))
        print(clip,len(ws),result['K5']['reasons'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    run(parser.parse_args().follow)
