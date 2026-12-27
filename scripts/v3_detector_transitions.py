"""Verify per-frame support of publisher target vs K5 segment on each held recording."""
from collections import Counter
import torch
from v3_detector_head import OUT,read,sha,dump
from v3_mob_ssl import OUT as INDEX
from v3_mob_pairs import usable, iou
from v3_mob_resolution import aggregate


def transitions(row,boxes):
    last=None
    changes=[]
    counts=Counter()
    for t,frame,box in zip(row['tracks'],row['detections'],boxes,strict=True):
        overlaps=[d for d in frame['detections'] if iou(d['box'],box)>=.3]
        strong=sum(d['confidence']>=.18 for d in overlaps)
        state='duplicate' if strong>1 else 'strong' if strong else 'weak' if overlaps else 'absent'
        kind='gap' if t is None else 'switch' if last is not None and last!=t else 'tracked'
        counts[state+'_'+kind]+=1
        if kind!='tracked':
            changes.append(dict(frame=frame['frame'],track=t,previous=last,support=state,kind=kind))
        if t is not None:last=t
    return counts,changes


def run():
    path=OUT/'tracking/report.json'
    report=read(path)
    if report['plan']!=sha(OUT/'tracking/plan.json'):raise ValueError('wrong experiment')
    clips=report['clips']
    modes={n+'_'+s for n in ('yolo26m','yolov8m') for s in ('before','after')}
    if set(report['scores'])!=modes:raise ValueError('incomplete comparison')
    result={}
    for mode in sorted(modes):
        if aggregate(clips,mode)!=report['scores'][mode]:raise ValueError('wrong aggregate')
        counts=Counter()
        evidence={}
        for clip in clips:
            source=INDEX/(clip['clip']+'.pt')
            if sha(source)!=clip['index']:raise ValueError('changed annotations')
            reference=torch.load(source,weights_only=True)
            middle=reference['windows'][len(reference['windows'])//2]
            row=clip['runs'][mode]
            if (reference['sha256']!=clip['source'] or middle['frames']!=clip['frames']
                or middle['track']!=clip['track'] or [d['frame'] for d in row['detections']]!=clip['frames']
                or len(clip['frames'])!=16):
                raise ValueError('wrong motion sequence')
            if row['reason']!='mixed_person' and usable(row['tracks'],[d['time'] for d in row['detections']])!=row['reason']:
                raise ValueError('wrong eligibility')
            stats,events=transitions(row,middle['boxes'])
            counts.update(stats)
            evidence[clip['clip']]=dict(reason=row['reason'],counts=stats,events=events)
        if len(evidence)!=len(clips) or counts.total()!=16*len(clips):raise ValueError('coverage')
        result[mode]=dict(counts=counts,evidence=evidence)
        print(mode,counts)
    dump(path.with_name('attribution.json'),dict(source=sha(path),code=sha(__file__),results=result,
         diagnostic_only=True,approved_frames=0,blind=0))


if __name__=='__main__':
    run()
