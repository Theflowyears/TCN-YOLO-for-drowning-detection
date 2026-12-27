"""K9 control. Allow an isolated weak second observation after a strong track birth."""
from collections import Counter
import cv2
from v3_mob_pairs import plans, images, read, sha, DEST, V, PIN, Detection, Metrics, observe, summary, usable, dump
from drone_rescue.tracking.v3 import V3TrackManager, _hist, _cost, iou
from v3_mob_weak import OUT as CONTROL

OUT = V/'tracking/mob_bridge'


class BridgeManager(V3TrackManager):
    def update(self, detections, frame_index, *, low_confidence=(), frame=None, timestamp=None, exclude_boxes=()):
        tracks = super().update(detections, frame_index, low_confidence=low_confidence,
                                frame=frame, timestamp=timestamp, exclude_boxes=exclude_boxes)
        self.bridges = []
        for t in tracks:
            if (t.hits != 1 or t.last_index == frame_index or t.ambiguous
                    or self.last_time-t.observed_at > .2+1e-8):
                continue
            # Keep the original one-to-one assignments. No birth and no revival of dormant IDs.
            near = [d for d in low_confidence if iou(t.predicted_box,d.bbox) >= .25]
            if len(near) != 1:
                continue
            d = near[0]
            if iou(t.predicted_box,d.bbox) < .5:
                continue
            if any(iou(d.bbox,x.bbox) >= .25 for x in detections):
                continue
            if any(other is not t and max(iou(d.bbox,other.predicted_box),iou(d.bbox,other.bbox)) >= .25
                   for other in self.active_tracks()+self.retired):
                continue
            appearance = _hist(frame,d.bbox) if frame is not None else None
            if _cost(t,d,appearance,True,self.max_area_ratio,weak=True) > .35:
                continue
            t.observe(d,self.last_time,frame_index,appearance,False)
            self.bridges.append(t.track_id)
        return tracks


def trial(w, frames, rows, fps):
    tracker = BridgeManager(fps)
    metric = Metrics()
    times, ids, owners, mixed = [], [], {}, set()
    bridges = 0
    for f,t,im,rec in frames:
        if rec['frame']!=f or abs(rec['time']-t)>1e-6 or f!=w['frames'][len(times)]:
            raise ValueError('mismatched detector clock')
        times.append(t)
        dets = [Detection(0,tuple(d['box']),d['confidence']) for d in rec['detections']]
        truth = [dict(id=k,box=b) for k,b in rows[f][2].items()]
        match = observe(tracker,metric,truth,dets,f,t,im)
        bridges += len(tracker.bridges)
        for person,d in match.items():
            tid = d['track_id']
            if owners.setdefault(tid,person)!=person:
                mixed.add(tid)
        ids.append(match.get(w['track'],{}).get('track_id'))
    reason = 'mixed_person' if mixed.intersection(ids) else usable(ids,times)
    return dict(counts=metric.counts(),reason=reason,mixed=len(mixed),ids=ids,bridges=bridges)


def totals(rows):
    out = dict(windows=len(rows),bridges=sum(r['K9']['bridges'] for r in rows),
               transitions=Counter(r['K5']['reason']+'->'+r['K9']['reason'] for r in rows))
    for key in ('K5','K9'):
        total = Counter()
        for r in rows:
            total.update(r[key]['counts'])
        out[key] = dict(summary(total,partial=True),unmatched=total['pred']-total['hits'],
                        mixed_tracks=sum(r[key]['mixed'] for r in rows),
                        eligible=sum(r[key]['reason']=='paired' for r in rows))
    return out


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    audit = read(V/'reports/mob_audit.json')
    for name,h in audit['evidence'].items():
        if sha(V/name)!=h:
            raise ValueError('changed MOB control')
    baseline = read(CONTROL/'report.json')
    refs = {r['clip']:r['sha256'] for r in baseline['rows']}
    code = {p:sha(p) for p in (__file__,'scripts/v3_mob_pairs.py','scripts/v3_pair.py',
            'scripts/v3_track_eval.py','src/drone_rescue/tracking/v3.py','src/drone_rescue/tracking/tracker.py',
            'src/drone_rescue/tracking/geometry.py','scripts/v3_mob_detect.py')}
    all_rows, clips = [], []
    for path,pack,rows,selected,index in plans():
        clip = path.stem
        control = CONTROL/(clip+'.json')
        if sha(control)!=refs[clip]:
            raise ValueError('wrong baseline')
        old = read(control)
        cache = DEST/(clip+'.json')
        if (old['key']['detections']!=sha(cache) or old['key']['model']!=PIN or
            old['key']['index']!=index or old['key']['source']!=pack['sha256'] or
            any(code[p]!=old['key']['dependencies'][p] for p in code if p!=__file__)):
            raise ValueError('incompatible control')
        key = dict(code=code,control=refs[clip])
        dest = OUT/(clip+'.json')
        if not dest.exists():
            batch, result = [], []
            for (f,t,im),rec in zip(images(path,pack,rows,selected),read(cache)['frames'],strict=True):
                batch.append((f,t,im,rec))
                if len(batch)==16:
                    w = pack['windows'][len(result)]
                    base = old['windows'][len(result)]
                    if base['first']!=w['frames'][0] or base['track']!=w['track']:
                        raise ValueError('different window')
                    result.append(dict(first=base['first'],track=w['track'],K5=base['K5'],
                                       K9=trial(w,batch,rows,pack['fps'])))
                    batch.clear()
            if batch or len(result)!=len(old['windows']):
                raise ValueError('truncated replay')
            dump(dest,dict(key=key,windows=result))
        data = read(dest)
        if data['key']!=key:
            raise ValueError('stale bridge experiment')
        all_rows.extend(data['windows'])
        clips.append(dict(clip=clip,sha256=sha(dest),counts=totals(data['windows'])))
        counts = totals(all_rows)
        print(clip,len(clips),counts['bridges'],counts['K9']['eligible'],flush=True)
    if counts['K5']!=baseline['counts']['K5'] or len(clips)!=len(refs):
        raise ValueError('K5 not reproduced')
    dump(OUT/'report.json',dict(diagnostic_only=True,approved_frames=0,blind=0,source_groups=1,
         control=sha(CONTROL/'report.json'),code=code,clips=len(clips),rows=clips,counts=counts))


if __name__=='__main__':
    main()
