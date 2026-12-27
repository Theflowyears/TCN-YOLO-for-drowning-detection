"""Per-stage diagnostic replay with frozen boxes and publisher track IDs."""
from collections import Counter,defaultdict
import time
import cv2
from v3_mot_tracking import OUT,DEST,read,sha,dump,plan,annotations,stamps,load_image,Detection,Metrics,summary,V3TrackManager
from v3_track_eval import STAGES
from v3_mot_verify import assignment

FOLDER=OUT/'stages'


def replay(clip,rows):
    stamps_s=stamps(clip)
    fps=(len(stamps_s)-1)/stamps_s[-1]
    trackers={s:V3TrackManager(fps,s,min_hits=1,max_area_ratio=3.) for s in STAGES}
    metrics={s:Metrics() for s in STAGES}
    misses={s:Counter() for s in STAGES}
    for i,(f,row) in enumerate(zip(clip['frames'][::3],rows,strict=True)):
        if row['id']!=f['id']:raise ValueError('frame misalignment')
        frame=load_image(DEST/'frames'/f"{f['id']}.jpg",f)
        truth=[dict(id=k,box=b) for k,b in f['people'].items()]
        det=[Detection(d['cls'],tuple(d['box']),d['c']) for d in row['detections']]
        strong=[d for d in det if d.confidence>=.18]
        weak=tuple(d for d in det if .06<=d.confidence<.18)
        high=assignment(f['people'],[dict(box=d.bbox) for d in strong])
        any_det=assignment(f['people'],row['detections'])
        for stage,m in trackers.items():
            tracks=m.update(strong,i*3,low_confidence=weak,frame=frame,timestamp=stamps_s[i*3])
            current=[t for t in tracks if t.last_index==i*3]
            stat=metrics[stage]
            stat.update(truth,current)
            stat.c['camera']+=int(m.camera['applied'])
            stat.c['duplicates']+=m.duplicates
            stat.c['deferred']+=len(m.unassigned_boxes)
            hits=assignment(f['people'],[dict(box=t.bbox) for t in current])
            deferred=assignment(f['people'],[dict(box=b) for b in m.unassigned_boxes])
            for person in set(f['people'])-hits:
                reason=('deferred' if person in deferred else 'strong_unmatched' if person in high
                        else 'weak_unmatched' if person in any_det else 'not_localized')
                misses[stage][reason]+=1
            m.clear_finished()
    return {k:dict(counts=dict(v.counts()),misses=misses[k]) for k,v in metrics.items()}


def run(follow):
    cv2.setNumThreads(1)
    FOLDER.mkdir(parents=True,exist_ok=True)
    clips=plan(annotations())['clips']
    done={}
    deadline=time.monotonic()+3600
    while True:
        ready=read(OUT/'progress.json')['clips']
        for c in clips:
            uid=str(c['video'])
            if uid not in ready or uid in done:continue
            for branch in ('motion','semantic'):
                p=OUT/f'{uid}_{branch}.json'
                if sha(p)!=ready[uid]['arms'][branch]['digest']:raise ValueError('changed detections')
                data=read(p)
                if any(sha(DEST/'frames'/(k+'.jpg'))!=v for k,v in data['key']['files'].items()):
                    raise ValueError('image changed')
                dest=FOLDER/p.name
                if not dest.exists():
                    results=replay(c,data['rows'])
                    if any(results[k]['counts']!=v for k,v in data['counts'].items()):
                        raise ValueError('failed to reproduce original K0/K5')
                    dump(dest,dict(code=sha(__file__),source=sha(p),results=results))
                r=read(dest)
                if r['code']!=sha(__file__) or r['source']!=sha(p):raise ValueError('stale results')
                done.setdefault(uid,{})[branch]=r['results']
                print(uid,branch,flush=True)
            stats={}
            for b in ('motion','semantic'):
                stats[b]={}
                for k in STAGES:
                    values=[r[b][k] for r in done.values()]
                    stats[b][k]=dict(summary(sum((Counter(v['counts']) for v in values),Counter())),
                        misses=sum((Counter(v['misses']) for v in values),Counter()))
            dump(FOLDER/'progress.json',dict(code=sha(__file__),evaluated=len(done),expected=len(clips),scores=stats,
                diagnostic_only=True,approved_frames=0,blind=0))
        if len(done)==len(clips) or not follow:return
        if time.monotonic()>deadline:raise TimeoutError('waiting for both detectors')
        time.sleep(10)


if __name__=='__main__':
    import sys
    run('--follow' in sys.argv)
