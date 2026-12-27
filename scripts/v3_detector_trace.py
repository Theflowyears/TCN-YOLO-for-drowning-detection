"""Separate live K5 deferral from a later ambiguity rejection by the paired supervision filter."""
from collections import Counter
from unittest.mock import patch
from v3_detector_geometry import DIR, OUT, read, dump, sha, cohort, replay, cv2, torch, aggregate
from drone_rescue.tracking.geometry import iou
import v3_mob_pairs as pairs


def cause(box,dets,tracks,deferred,matched):
    if matched:return 'accepted'
    if any(iou(box,b)>=.30 for b in tracks):return 'pairing_rejected'
    if any(iou(box,b)>=.30 for b in deferred):return 'tracker_deferred'
    strong=[d for d in dets if iou(box,d.bbox)>=.30]
    if any(d.confidence>=.18 for d in strong):return 'other_strong'
    return 'weak_only' if strong else 'absent'


def trace(clip,source):
    _,_,_,_,w,_=clip
    observe=pairs.observe
    events=[]
    def record(manager,metric,truth,dets,index,stamp,image):
        matches=observe(manager,metric,truth,dets,index,stamp,image)
        if manager.stage=='K5':
            expected=w['boxes'][len(events)]
            current={t.track_id:t.bbox for t in manager.active_tracks() if t.last_index==index}
            accepted=matches.get(w['track'])
            label=cause(expected,dets,current.values(),manager.unassigned_boxes,accepted)
            events.append(dict(frame=index,reason=label,
                selected=accepted['track_id'] if accepted else None,
                candidates={k:iou(b,expected) for k,b in current.items() if iou(b,expected)>=.30},
                deferred=[iou(expected,b) for b in manager.unassigned_boxes if iou(expected,b)>=.30]))
        return matches
    with patch.object(pairs,'observe',record):
        result=replay(clip,source['detections'])
    if result!=source or [e['frame'] for e in events]!=w['frames']:
        raise ValueError('different replay')
    for e,k in zip(events,result['tracks'],strict=True):
        if e['selected']!=k:
            if k is not None:raise ValueError('unexpected target identity')
            e['reason']='invalid_patch'
    return events


def audit():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    path=DIR/'report.json'
    report=read(path)
    plan=read(DIR/'plan.json')
    if (report['plan']!=sha(DIR/'plan.json') or plan['code']!=sha('scripts/v3_detector_geometry.py')
            or any(sha(p)!=h for p,h in plan['deps'].items())):
        raise ValueError('changed geometry plan')
    clips=list(cohort(read(OUT/'manifest.json')))
    if len(clips)!=7:raise ValueError('missing replay inputs')
    modes={}
    expected=set(report['files'])
    for mode,scores in report['scores'].items():
        results=[]
        for clip in clips:
            file=DIR/f'{mode}_{clip[0]}.json'
            expected.remove(file.name)
            if sha(file)!=report['files'][file.name]:raise ValueError('changed geometry cache')
            rec=read(file)
            if set(rec['runs'])!=set(scores) or rec['key']['plan']!=report['plan']:
                raise ValueError('wrong observation')
            results.append(rec)
        for k,score in scores.items():
            if aggregate(results,k)!=score:raise ValueError('different totals')
            counts=Counter()
            details={}
            for clip,rec in zip(clips,results,strict=True):
                events=trace(clip,rec['runs'][k])
                counts.update(e['reason'] for e in events)
                details[clip[0]]=events
            if counts.total()!=112:raise ValueError('wrong coverage')
            modes[mode+'_'+k]=dict(counts=counts,events=details)
            print(mode,k,counts,flush=True)
    if expected:raise ValueError('extra predictions')
    dump(DIR/'verified.json',dict(source=sha(path),code=sha(__file__),diagnostic_only=True,
         approved_frames=0,blind=0,modes=modes))


if __name__=='__main__':
    audit()
