"""Compare K8 with K5 on identical MOBDrone detections. No alert policy or true role."""
import time
from collections import Counter
import cv2
from v3_mob_pairs import plans,images,read,sha,DEST,V,PIN,Detection,Metrics,observe,summary,usable,dump
from drone_rescue.tracking.weak_start import WeakStartManager,V3TrackManager

OUT=V/'tracking/mob_weak'


def trial(w,frames,rows,fps):
    trackers={'K5':V3TrackManager(fps,'K5'),'K8':WeakStartManager(fps)}
    metrics={k:Metrics() for k in trackers}
    ids={k:[] for k in trackers}
    owners={k:{} for k in trackers}
    mixed={k:set() for k in trackers}
    times=[]
    promotions=0
    for f,t,im,rec in frames:
        if rec['frame']!=f or abs(rec['time']-t)>1e-6 or f!=w['frames'][len(times)]:
            raise ValueError('wrong detection clock')
        times.append(t)
        dets=[Detection(0,tuple(d['box']),d['confidence']) for d in rec['detections']]
        truth=[dict(id=k,box=b) for k,b in rows[f][2].items()]
        for k,tracker in trackers.items():
            match=observe(tracker,metrics[k],truth,dets,f,t,im)
            for person,d in match.items():
                tid=d['track_id']
                if owners[k].setdefault(tid,person)!=person:mixed[k].add(tid)
            ids[k].append(match.get(w['track'],{}).get('track_id'))
        promotions+=len(trackers['K8'].supported)
    result=dict(first=w['frames'][0],track=w['track'],supported=promotions)
    for k in trackers:
        reason='mixed_person' if mixed[k].intersection(ids[k]) else usable(ids[k],times)
        result[k]=dict(counts=metrics[k].counts(),reason=reason,mixed=len(mixed[k]),ids=ids[k])
    return result


def score(windows):
    output=dict(windows=len(windows),supported=sum(w['supported'] for w in windows),
                transitions=Counter(w['K5']['reason']+'->'+w['K8']['reason'] for w in windows))
    for k in ('K5','K8'):
        total=Counter()
        for w in windows:total.update(w[k]['counts'])
        output[k]=dict(summary(total,partial=True),unmatched=total['pred']-total['hits'],
                       mixed_tracks=sum(w[k]['mixed'] for w in windows),
                       eligible=sum(w[k]['reason']=='paired' for w in windows))
    return output


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    all_windows=[]
    clips=[]
    code={p:sha(p) for p in (__file__,'scripts/v3_mob_detect.py','scripts/v3_mob_pairs.py',
          'scripts/v3_track_eval.py','scripts/v3_pair.py','src/drone_rescue/tracking/weak_start.py',
          'src/drone_rescue/tracking/v3.py','src/drone_rescue/tracking/tracker.py','src/drone_rescue/tracking/geometry.py')}
    for path,pack,rows,selected,index in plans():
        clip=path.stem
        deadline=time.monotonic()+900
        while True:
            lookup={r['clip']:r['digest'] for r in read(DEST/'report.json')['rows']}
            if clip in lookup:break
            if time.monotonic()>deadline:raise ValueError('pending '+clip)
            time.sleep(5)
        cache=DEST/(clip+'.json')
        if sha(cache)!=lookup[clip]:raise ValueError('detector hash mismatch')
        data=read(cache)
        key=dict(source=pack['sha256'],index=index,model=PIN,code=code['scripts/v3_mob_detect.py'])
        if any(data['key'][k]!=v for k,v in key.items()):raise ValueError('changed detector')
        key.update(detections=lookup[clip],dependencies=code)
        dest=OUT/(clip+'.json')
        if not dest.exists():
            ws=[]
            batch=[]
            for (f,t,im),record in zip(images(path,pack,rows,selected),data['frames'],strict=True):
                batch.append((f,t,im,record))
                if len(batch)==16:
                    ws.append(trial(pack['windows'][len(ws)],batch,rows,pack['fps']))
                    batch.clear()
            if batch or len(ws)!=len(pack['windows']):raise ValueError('short replay')
            dump(dest,dict(key=key,windows=ws,diagnostic_only=True))
        result=read(dest)
        if result['key']!=key:raise ValueError('changed experiment')
        all_windows.extend(result['windows'])
        clips.append(dict(clip=clip,sha256=sha(dest),counts=score(result['windows'])))
        total=score(all_windows)
        dump(OUT/'report.json',dict(diagnostic_only=True,source_groups=1,clips=len(clips),rows=clips,
             counts=total,variable='three consecutive isolated weak boxes for small target initiation',
             limitation='Incomplete annotations. Unmatched predictions do not establish false alarms.'))
        print(clip,total['windows'],total['supported'],total['K5']['eligible'],total['K8']['eligible'],flush=True)


if __name__=='__main__':main()
