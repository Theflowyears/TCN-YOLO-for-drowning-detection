"""Standalone K6 diagnostic. Reconsider deferred strong observations using
the best feasible *global* alternative, with unmatched choices. No time,
label, confidence or cost thresholds are relaxed and no vote history is merged.
Uses only cached detections and source frames. Never edits E19.
"""
from collections import Counter
import json
import numpy as np
from scipy.optimize import linear_sum_assignment

from v3_track_parts import OUT,ROOT,clip_from_row,digest,cv2
from v3_track_eval import Metrics,summary
from drone_rescue.tracking.v3 import V3TrackManager,_hist,_cost
from drone_rescue.tracking.geometry import Detection,iou


def certain_pairs(costs):
    """Profit over skipping a detection. Dummy columns allow any track to opt out."""
    costs=np.asarray(costs,float)
    if costs.ndim!=2 or not np.isfinite(costs).all():
        raise ValueError('invalid assignment')
    m,n=costs.shape
    gain=np.zeros((m,n+m))
    gain[:,:n]=np.maximum(0,.55-costs)
    def opt():
        i,j=linear_sum_assignment(-gain)
        return gain[i,j].sum(),list(zip(i,j))
    best,edges=opt()
    selected=[]
    for i,j in edges:
        saved=gain[i,j]
        if saved<.10-1e-9:
            continue
        gain[i,j]=0.
        margin=best-opt()[0]
        gain[i,j]=saved
        if margin>=.10-1e-9:
            selected.append((int(i),int(j),float(margin)))
    return selected


class RecoveryManager(V3TrackManager):
    """Opt-in counterfactual only, no blind or live integration."""
    def __init__(self,fps):
        super().__init__(fps,'K5')
        self.resolved=[]

    def update(self,detections,frame_index,*,low_confidence=(),frame=None,timestamp=None,exclude_boxes=()):
        tracks=super().update(detections,frame_index,low_confidence=low_confidence,frame=frame,
                              timestamp=timestamp,exclude_boxes=exclude_boxes)
        self.resolved=[]
        if not self.unassigned_boxes:
            return tracks
        pool=[t for t in tracks if t.last_index!=frame_index]
        strong={tuple(d.bbox):d for d in sorted(detections,key=lambda d:d.confidence)}
        candidates=[(strong[tuple(b)],_hist(frame,b)) for b in self.unassigned_boxes if tuple(b) in strong]
        if not pool or not candidates:
            return tracks
        costs=[[_cost(t,d,h,True,self.max_area_ratio) for d,h in candidates] for t in pool]
        for i,j,margin in certain_pairs(costs):
            t=pool[i]
            if not t.ambiguous:
                continue
            d,h=candidates[j]
            t.observe(d,self.last_time,frame_index,h,False)
            self.unassigned_boxes.remove(d.bbox)
            self.resolved.append(dict(track=t.track_id,margin=margin,box=d.bbox))
        return tracks


def diagnose(clip):
    """Describe misses on each scored sample relative to the event target."""
    manager=RecoveryManager(clip['fps'])
    cap=cv2.VideoCapture(clip['video'])
    if not cap.isOpened():
        raise ValueError('source video')
    metrics=Metrics()
    causes=Counter()
    gaps=[]
    previous=-1
    try:
        if clip['start_frame'] and not cap.set(cv2.CAP_PROP_POS_FRAMES,clip['start_frame']):
            raise ValueError('seek')
        for r in clip['frames']:
            f=r['frame']
            for _ in range(previous+1,f+1):
                if not cap.grab():
                    raise ValueError('unexpected EOF')
            previous=f
            ok,frame=cap.retrieve()
            if not ok:
                raise ValueError('decode')
            ds=[Detection(d['class_id'],tuple(d['box']),d['confidence']) for d in r['detections']]
            tracks=manager.update([x for x in ds if x.confidence>=.18],f,timestamp=r['time'],frame=frame,
                                  low_confidence=tuple(x for x in ds if .06<=x.confidence<.18))
            observed=[t for t in tracks if t.last_index==f]
            metrics.update(r['truth'],observed)
            metrics.c['deferred']+=len(manager.unassigned_boxes)
            metrics.c['camera']+=int(manager.camera['applied'])
            metrics.c['duplicates']+=manager.duplicates
            causes['resolved_all']+=len(manager.resolved)
            # One annotated target at a time in this particular regression set.
            if len(r['truth'])>1:
                raise ValueError('requires concurrent assignment')
            if r['truth']:
                box=r['truth'][0]['box']
                old=any(iou(t['box'],box)>=.3 for t in r['recorded'])
                new=any(iou(t.bbox,box)>=.3 for t in observed)
                p=max((x.confidence for x in ds if iou(x.bbox,box)>=.30),default=0.)
                if not old or not new:
                    state=('recovered' if new else 'regressed' if old else 'no_matching_detection' if p<.06
                           else 'low_confidence_only' if p<.18 else 'deferred_or_suppressed')
                    causes[state]+=1
                    gaps.append(dict(frame=f,source_frame=clip['start_frame']+f,best_confidence=p,state=state))
            manager.clear_finished()
    finally:
        cap.release()
    return metrics.counts(),causes,gaps


def main():
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    labs=json.loads((ROOT/'outputs/joint/maritime-waterborne-rescue-diagnostic.json').read_text())
    report=dict(diagnostic_only=True,selected=False,method='global_alternative_margin',branches={})
    videos={}
    for branch in ('motion','semantic'):
        original=json.loads((OUT/f'E19_{branch}_comparison.json').read_text())
        counts,causes=Counter(),Counter()
        records=[]
        for item in original['clips']:
            i=item['clip']
            part=OUT/f'E19/parts/{branch}-{i}.json'
            if digest(part)!=item['part_sha256']:
                raise ValueError('changed detections')
            row=json.loads(part.read_text())['row']
            path=ROOT/row['video']
            if path not in videos:
                videos[path]=digest(path)
            if videos[path]!=item['source_sha256']:
                raise ValueError('changed source')
            m,c,g=diagnose(clip_from_row(i,row,labs[i]))
            counts.update(m)
            causes.update(c)
            records.append(dict(clip=i,counts=c,gaps=g,K6=summary(m,True),K5=item['scores']['K5']))
        report['branches'][branch]=dict(K5=original['scores']['K5'],K6=summary(counts,True),counts=causes,clips=records)
        print(branch,summary(counts,True),causes,flush=True)
    (OUT/'K6_diagnostic.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
