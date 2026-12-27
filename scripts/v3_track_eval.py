"""Compare K0..K5 on identical replay inputs without fitting.

Input JSON array of clips: group, fps, video, source_sha256, start_frame (optional),
split=development, reviewed, license_ok, complete_ids, scene, annotation_source,
frames [{frame, time (optional), truth:[{id, box, distress}], detections:[{box,
confidence}], exclude_boxes (optional)}]. Frames are clip-relative, boxes xyxy
normalized. Historical replay contains positive-only truth and previously
scored boxes, not all detections. Never compare it to full-set MOT thresholds.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import sys
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from drone_rescue.tracking.v3 import STAGES,V3TrackManager
from drone_rescue.tracking.geometry import Detection,iou
from drone_rescue.evaluation.video_alerts import interpolate_box

OUT=ROOT/'outputs/experiments/dual_v3/tracking'
SCENES=('single','crossing','crowd','rescue','occlusion','waves','vessel','tiny')


class Metrics:
    """Count identity switches across misses; fragmentation counts tracked to lost to tracked."""
    def __init__(self):
        self.last={}
        self.lost=set()
        self.identities={}
        self.c=Counter()
        self.pairs=Counter()
        self.high=Counter()

    def update(self,truth,predictions):
        ids=[str(t['id']) for t in truth]
        if len(set(ids))!=len(ids) or len({t.track_id for t in predictions})!=len(predictions):
            raise ValueError('duplicate identity')
        self.c['gt']+=len(ids)
        self.c['pred']+=len(predictions)
        matches={}
        if truth and predictions:
            overlaps=np.array([[iou(g['box'],p.bbox) for p in predictions] for g in truth])
            # Global candidate counts for standard ID assignment (not per-frame matches).
            for i,j in zip(*np.where(overlaps>=.30)):
                self.pairs[ids[i],predictions[j].track_id]+=1
            for i,j in zip(*linear_sum_assignment(np.where(overlaps>=.30,1-overlaps,1e6))):
                if overlaps[i,j]>=.30:
                    matches[ids[i]]=predictions[j]
        for k,g in zip(ids,truth,strict=True):
            distressed=g.get('distress') is True
            self.c['distress']+=int(distressed)
            if k not in matches:
                if k in self.last:
                    self.lost.add(k)
                continue
            t=matches[k]
            self.c['hits']+=1
            self.c['ambiguous']+=int(t.ambiguous)
            if distressed and not t.ambiguous:
                self.c['covered']+=1
                self.high[k,t.track_id]+=1
            if k in self.last:
                self.c['switches']+=int(self.last[k]!=t.track_id)
                self.c['fragments']+=int(k in self.lost)
            self.last[k]=t.track_id
            self.lost.discard(k)
            prev=self.identities.get(t.identity)
            if prev and prev[1]!=t.track_id:
                self.c['restored']+=1
                self.c['wrong_restores']+=int(prev[0]!=k)
            self.identities[t.identity]=(k,t.track_id)

    def counts(self):
        totals=self.c.copy()
        if self.pairs:
            left={k:i for i,k in enumerate(sorted({x for x,_ in self.pairs}))}
            right={k:i for i,k in enumerate(sorted({x for _,x in self.pairs}))}
            scores=np.zeros((len(left),len(right)),int)
            for (x,y),v in self.pairs.items():
                scores[left[x],right[y]]=v
            totals['idtp']=int(scores[linear_sum_assignment(-scores)].sum())
        best=Counter()
        for (k,_),v in self.high.items():
            best[k]=max(best[k],v)
        totals['dominant']=sum(best.values())
        return totals


def summary(c,partial=False):
    def ratio(a,b):
        return a/b if b else None
    return dict(truth=c['gt'],hits=c['hits'],recall=ratio(c['hits'],c['gt']),
                idf1=None if partial else ratio(2*c['idtp'],c['gt']+c['pred']),
                idsw=c['switches'],fragments=c['fragments'],ambiguous=c['ambiguous'],
                restored=c['restored'],wrong_restores=None if partial else c['wrong_restores'],
                distress_coverage=ratio(c['covered'],c['distress']),
                dominant_track_coverage=ratio(c['dominant'],c['distress']),
                camera_frames=c['camera'],suppressed=c['duplicates'],deferred_detections=c['deferred'])


def evaluate(clip):
    managers={s:V3TrackManager(clip['fps'],s) for s in STAGES}
    stats={s:Metrics() for s in STAGES}
    cap=None
    if clip.get('video'):
        cap=cv2.VideoCapture(clip['video'])
        if not cap.isOpened():
            raise ValueError('missing video')
        if clip.get('start_frame') and not cap.set(cv2.CAP_PROP_POS_FRAMES,clip['start_frame']):
            cap.release()
            raise ValueError('seek failed')
    previous=-1
    try:
        for row in clip['frames']:
            index=row['frame']
            image=row.get('image')
            if cap:
                for _ in range(previous+1,index+1):
                    if not cap.grab():
                        raise ValueError('truncated video')
                ok,image=cap.retrieve()
                if not ok:
                    raise ValueError('decode failed')
                previous=index
            dets=[Detection(d.get('class_id',0),tuple(d['box']),d['confidence']) for d in row['detections']]
            strong=[d for d in dets if d.confidence>=.18]
            weak=tuple(d for d in dets if .06<=d.confidence<.18)
            for s,manager in managers.items():
                tracks=manager.update(strong,index,frame=image,low_confidence=weak,
                                      timestamp=row.get('time'),exclude_boxes=row.get('exclude_boxes',()))
                stats[s].update(row['truth'],[t for t in tracks if t.last_index==index])
                stats[s].c['camera']+=int(manager.camera['applied'])
                stats[s].c['duplicates']+=manager.duplicates
                stats[s].c['deferred']+=len(manager.unassigned_boxes)
                if s=='K5' and 'recorded' in row:
                    expected=[(t['track'],tuple(t['box']),t['identity']) for t in row['recorded']]
                    actual=[(t.track_id,t.bbox,t.identity) for t in tracks if t.last_index==index]
                    if actual!=expected:
                        raise ValueError(f'K5 mismatch clip {clip["clip"]} frame {index}')
                manager.clear_finished()
    finally:
        if cap:
            cap.release()
    return {s:stat.counts() for s,stat in stats.items()}


def simulation(fps=60):
    rng=np.random.default_rng(42)
    static=rng.integers(0,100,size=(200,320,3),dtype=np.uint8)
    rows=[]
    for n in range(40):
        a=.15+.014*n
        b=.76-.014*n
        truth=[dict(id='A',box=[a,.35,a+.08,.46],distress=True),
               dict(id='B',box=[b,.35,b+.08,.46],distress=False)]
        image=np.roll(static,n,axis=1)
        detections=[]
        for j,t in enumerate(truth):
            l,u,r,v=t['box']
            image[int(u*200):int(v*200),int(l*320):int(r*320)]=[(0,0,255),(255,0,0)][j]
            if j==0 and n in (9,10):
                continue
            detections.append(dict(box=t['box'],confidence=.8))
        if n==30:
            detections.append(dict(detections[0],confidence=.3))
        rows.append(dict(frame=round(n*fps/10),truth=truth,detections=detections,image=image))
    return [dict(group='synthetic',fps=fps,frames=rows)]


def historical():
    v2=ROOT/'outputs/experiments/dual_v2'
    cache=json.loads((v2/'motion.jsonl.cache').read_text())
    labels=json.loads((ROOT/'outputs/joint/maritime-waterborne-rescue-diagnostic.json').read_text())
    if hashlib.sha256(json.dumps(cache['rows'],sort_keys=True).encode()).hexdigest()!=cache['checksum']:
        raise ValueError('changed cache')
    verified={}
    for i,(r,lab) in enumerate(zip(cache['rows'],labels,strict=True)):
        if not lab['events']:
            continue
        path=Path(r['video'])
        if path not in verified:
            with path.open('rb') as source:
                verified[path]=hashlib.file_digest(source,'sha256').hexdigest()
        if (verified[path]!=r['video_sha256'] or path.name!=Path(lab['video']).name or
                r['start_frame']!=lab.get('start_frame',0) or r['end_frame']!=lab.get('end_frame')):
            raise ValueError('misaligned clip')
        frames=defaultdict(list)
        for o in r['evidence']:
            frames[o['frame']].append(dict(box=o['box'],confidence=o['confidence']))
        stride=max(1,r['fps']/10)
        rows=[]
        for f in sorted(set(frames)|{round(j*stride) for j in range(math.ceil(r['frame_count']/stride))}):
            if f>=r['frame_count']:
                continue
            truth=[dict(id=str(j),box=interpolate_box(b,f),distress=True)
                   for j,((start,end),b) in enumerate(zip(lab['events'],lab['event_targets'],strict=True))
                   if start<=f<end]
            rows.append(dict(frame=f,truth=truth,detections=frames[f]))
        yield dict(group=lab['group'],clip=i,video=str(path),fps=r['fps'],start_frame=r['start_frame'],frames=rows)


def validate_development(clips,registry):
    """Protect history and reject duplicate coverage even across different scene labels."""
    from prepare_dual import components,canonical
    from historical_holdouts import protection
    history=protection(ROOT/'outputs/joint')
    if history['missing']:
        raise ValueError('cannot verify historical holdouts')
    excluded_hashes=set(history['blocked']['hash'])
    excluded_groups=set(map(canonical,history['blocked']['group']))
    rows=[json.loads(line) for line in registry.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not rows or any(r.get('split') not in ('train','blind','regression','development') for r in rows):
        raise ValueError('missing partition registry')
    authorized={(r['source_sha256'],canonical(r['group'])) for r in rows if r['split']=='development'}
    intervals=defaultdict(list)
    verified={}
    for c in clips:
        if (c.get('split')!='development' or any(c.get(k) is not True for k in
                ('reviewed','license_ok','complete_ids')) or not c.get('annotation_source')
                or c.get('scene') not in SCENES or not c.get('frames')):
            raise ValueError('complete reviewed development clips required')
        source=c['source_sha256']
        group=canonical(c['group'])
        if (source in excluded_hashes or c.get('parent_sha256') in excluded_hashes
                or group in excluded_groups or (source,group) not in authorized):
            raise ValueError('unregistered or historical footage')
        path=Path(c['video']).resolve(strict=True)
        if path not in verified:
            with path.open('rb') as f:
                verified[path]=hashlib.file_digest(f,'sha256').hexdigest()
        if verified[path]!=source:
            raise ValueError('recording hash mismatch')
        start=c.get('start_frame',0)
        stop=start+c['frames'][-1]['frame']+1
        if type(start)!=int or start<0 or stop<=start or any(start<e and l<stop for l,e in intervals[source]):
            raise ValueError('invalid or overlapping tracking clips')
        intervals[source].append((start,stop))
        previous=-1
        for row in c['frames']:
            if type(row['frame'])!=int or row['frame']<=previous:
                raise ValueError('non-monotone frame index')
            previous=row['frame']
            for target in row['truth']:
                l,t,r,b=target['box']
                if not (0<=l<r<=1 and 0<=t<b<=1) or target['id'] in ('',None):
                    raise ValueError('invalid identity or geometry')
    components(rows+clips)
    for c in clips:
        c['group']=c['canonical_group']


def tracking_targets(scores):
    base=scores['K0']
    def check(a,b,delta):
        return None if a is None or b is None else b-a>=delta-1e-9
    return {name:dict(idf1=check(base['idf1'],row['idf1'],.05),
                      recall=check(base['recall'],row['recall'],-.01),
                      idsw=row['idsw']<=.7*base['idsw'],
                      fragments=row['fragments']<=.7*base['fragments'],
                      wrong_restores=None if row['wrong_restores'] is None else row['wrong_restores']<=base['wrong_restores'],
                      coverage=check(base['distress_coverage'],row['distress_coverage'],.10),
                      wrong_target_alerts=None) for name,row in scores.items() if name!='K0'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--manifest',type=Path)
    mode.add_argument('--historical',action='store_true')
    parser.add_argument('--registry',type=Path,help='partition registry JSONL for development clips')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    kind='historical_proxy' if args.historical else 'manifest' if args.manifest else 'simulation'
    out=args.out or OUT/(kind+'.json')
    clips=(historical() if args.historical else json.loads(args.manifest.read_text(encoding='utf-8-sig'))
           if args.manifest else simulation())
    total={s:Counter() for s in STAGES}
    records=[]
    scenes=Counter()
    if args.manifest:
        if not args.registry:
            parser.error('development evaluation requires --registry')
        validate_development(clips,args.registry)
    for i,c in enumerate(clips):
        if not c['frames']:
            raise ValueError('empty clip')
        if args.manifest:
            scenes[c['scene']]+=1
        result=evaluate(c)
        for s in STAGES:
            total[s].update(result[s])
        records.append(dict(clip=c.get('clip',i),group=c['group'],
                            scores={s:summary(v,args.historical) for s,v in result.items()}))
        print(kind,i,flush=True)
    if not records:
        raise ValueError('no data')
    scores={s:summary(v,args.historical) for s,v in total.items()}
    groups=len(set(c['group'] for c in records)) if args.manifest else 0
    report=dict(scope=kind,diagnostic_only=True,groups=groups,group_shortfall=max(12-groups,0),
                scene_shortfall={k:max(10-scenes[k],0) for k in SCENES},
                scores=scores,clips=records,targets=tracking_targets(scores) if args.manifest else None)
    if args.manifest:
        report['input_sha256']={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in
                               [('manifest',args.manifest),('registry',args.registry)]}
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(scores['K0'],scores['K5'])


if __name__=='__main__':
    main()
