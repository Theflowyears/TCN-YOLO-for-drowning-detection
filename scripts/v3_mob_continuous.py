"""Replay K5/K9 with no reset at adjacent MOBDrone window boundaries."""
from collections import Counter
import cv2
from v3_mob_bridge import (BridgeManager,V3TrackManager,Metrics,Detection,observe,usable,
                           plans,images,read,sha,dump,summary,DEST,OUT as COLD,V)
from v3_mob_pairs import motion_patch, features
import torch

OUT=V/'paired/mob_continuous'
ARMS=('K5','K9')


def reduce_counts(records):
    out={}
    for name in ARMS:
        counts=Counter()
        reasons=Counter()
        for r in records:
            counts.update(r['counts'][name])
            reasons.update(w[name]['reason'] for w in r['windows'])
        out[name]=dict(summary(counts,partial=True),unmatched=counts['pred']-counts['hits'],
                       observed_wrong_restores=counts['wrong_restores'],reasons=reasons)
    return dict(**out,clips=len(records),segments=sum(r['segments'] for r in records),
                windows=sum(len(r['windows']) for r in records),bridges=sum(r['bridges'] for r in records),
                changes=Counter(w['K5']['reason']+'->'+w['K9']['reason'] for r in records for w in r['windows']))


def finish(result,metrics,mixed):
    for name in ARMS:
        result['counts'][name].update(metrics[name].counts())
        for w in reversed(result['windows']):
            if w['segment']!=result['segments']:
                break
            data=w[name]
            if mixed[name].intersection(data['ids']):
                data['reason']='mixed_person'
                data.pop('x',None)
                data.pop('mask',None)


def process(path,pack,rows,selected,records):
    fps=pack['fps']
    result=dict(counts={name:Counter() for name in ARMS},segments=0,bridges=0,windows=[])
    last=None
    batch=[]
    for (f,t,im),rec in zip(images(path,pack,rows,selected),records,strict=True):
        if rec['frame']!=f or abs(rec['time']-t)>1e-6 or (last is not None and t-last<.05):
            raise ValueError('invalid detection clock')
        if last is None or t-last>.15:
            if batch:
                raise ValueError('unplanned sampling gap')
            if last is not None:
                finish(result,metrics,mixed)
            result['segments']+=1
            trackers={'K5':V3TrackManager(fps),'K9':BridgeManager(fps)}
            metrics={k:Metrics() for k in ARMS}
            mixed={k:set() for k in ARMS}
            owners={k:{} for k in ARMS}
        last=t
        w=pack['windows'][len(result['windows'])]
        if f!=w['frames'][len(batch)]:
            raise ValueError('wrong frame')
        box=w['boxes'][len(batch)]
        item=dict(t=t,gt=(t,box,motion_patch(im,box)))
        truth=[dict(id=k,box=b) for k,b in rows[f][2].items()]
        dets=[Detection(0,tuple(d['box']),d['confidence']) for d in rec['detections']]
        for name,tracker in trackers.items():
            matches=observe(tracker,metrics[name],truth,dets,f,t,im)
            for person,d in matches.items():
                tid=d['track_id']
                if owners[name].setdefault(tid,person)!=person:
                    mixed[name].add(tid)
            d=matches.get(w['track'])
            patch=motion_patch(im,d['box']) if d else None
            item[name]=(d['track_id'],(t,d['box'],patch)) if patch is not None else (None,None)
        result['bridges']+=len(trackers['K9'].bridges)
        batch.append(item)
        if len(batch)==16:
            manual,mask=features([x['gt'] for x in batch])
            if not mask.all() or not torch.isfinite(manual).all():
                raise ValueError('invalid reference')
            pair=dict(**w,segment=result['segments'],manual=manual,times=[x['t'] for x in batch])
            for name in ARMS:
                ids,slots=zip(*(x[name] for x in batch))
                reason=usable(ids,pair['times'])
                pair[name]=dict(reason=reason,ids=list(ids),boxes=[x[1] if x else None for x in slots])
                if reason=='paired':
                    x,m=features(slots)
                    if not torch.isfinite(x).all() or x[~m].count_nonzero():
                        raise ValueError('invalid paired input')
                    pair[name].update(x=x,mask=m)
            result['windows'].append(pair)
            batch.clear()
    if batch or len(result['windows'])!=len(pack['windows']):
        raise ValueError('truncated replay')
    if last is not None:
        finish(result,metrics,mixed)
    result['counts']={k:dict(c) for k,c in result['counts'].items()}
    return result


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    cold=read(COLD/'report.json')
    refs={r['clip']:r['sha256'] for r in cold['rows']}
    if any(sha(p)!=h for p,h in cold['code'].items()):
        raise ValueError('stale control code')
    clips=[]
    results=[]
    for path,pack,rows,selected,index in plans():
        clip=path.stem
        control=COLD/(clip+'.json')
        detection=DEST/(clip+'.json')
        original=read(detection)
        if (sha(control)!=refs[clip] or original['key']['source']!=pack['sha256'] or
            original['key']['index']!=index or sha(detection)!=read(COLD.parent/'mob_weak'/(clip+'.json'))['key']['detections']
            or sha(COLD.parent/'mob_weak'/(clip+'.json'))!=read(control)['key']['control']):
            raise ValueError('invalid control')
        key=dict(code=sha(__file__),control=refs[clip],source=pack['sha256'],index=index)
        dest=OUT/(clip+'.pt')
        if not dest.exists():
            data=process(path,pack,rows,selected,original['frames'])
            torch.save(dict(key=key,diagnostic_only=True,**data),dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').rename(dest)
        r=torch.load(dest,weights_only=True)
        if r['key']!=key or not r['diagnostic_only']:
            raise ValueError('stale continuous pair')
        results.append(r)
        clips.append(dict(clip=clip,sha256=sha(dest),metrics=reduce_counts([r])))
        counts=reduce_counts(results)
        print(clip,len(clips),counts['segments'],counts['windows'],counts['K9']['reasons']['paired'],flush=True)
    if len(clips)!=len(refs) or counts['windows']!=cold['counts']['windows']:
        raise ValueError('incomplete controls')
    dump(OUT/'report.json',dict(diagnostic_only=True,blind=0,approved_frames=0,source_groups=1,
         control=sha(COLD/'report.json'),code=sha(__file__),counts=counts,rows=clips,
         limitation='Continuous tracking on adjacent sampled windows only. Motion inputs use local 16-slot histories. Partial truth.'))


if __name__=='__main__':
    main()
