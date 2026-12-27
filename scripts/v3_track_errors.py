"""Attribute E19 notifications only on already-exposed historical regression events."""
from collections import Counter
import json

from v3_track_eval import ROOT,OUT,interpolate_box,iou
from v3_decisions import replay,mistakes,labelled,CFG,read,digest


def describe(row,streams,index):
    for level in ('yellow','red'):
        for error in mistakes(row,level):
            f=error['frame']
            key=error['track']
            where=[(a,b) for a,b in zip(row['events'],row['event_targets'],strict=True)
                   if a[0]<=f<a[1]]
            if len(where)!=1:
                raise ValueError('requires one active target per frame')
            (start,end),anchors=where[0]
            branch='motion' if key.startswith('A:') else 'semantic'
            tracking=streams[branch]['rows'][index]['tracking']
            sample=next(x for x in tracking if x['frame']==f)
            target=interpolate_box(anchors,f)
            detected=max((p for box,p,_ in sample['detections'] if iou(box,target)>=.30),default=0.)
            tracked=any(iou(x['box'],target)>=.30 for x in sample['tracks'])
            deferred=any(iou(x,target)>=.30 for x in sample['uncertain'])
            earlier=[o for o in row['graded']['observations'] if o['track']==key and
                     max(start,f-.4*row['fps'])<=o['frame']<f]
            prior=max((iou(o['box'],interpolate_box(anchors,o['frame'])) for o in earlier),default=None)
            evidence=('same_branch_also_tracks_target' if tracked else
                      'target_deferred' if deferred else 'no_matching_detection' if not detected else
                      'low_confidence_only' if detected<.18 else 'unassigned')
            yield dict(error,level=level,clip=index,branch=branch,best_target_detection=detected,
                       target_state=evidence,prior_iou=prior,
                       prior_match=None if prior is None else prior>=.30)


def main():
    streams={k:read(OUT/f'E19/{k}.json') for k in ['motion','semantic']}
    for name,d in streams.items():
        if len(d['rows'])!=23 or d['checksum']!=digest(d['rows']):
            raise ValueError('incomplete stream')
        for i,r in enumerate(d['rows']):
            if read(OUT/f'E19/parts/{name}-{i}.json')!=dict(key=d['key'],row=r):
                raise ValueError('part mismatch')
    result=replay(read(CFG),streams,False)
    labs=read(ROOT/'outputs/joint/maritime-waterborne-rescue-diagnostic.json')
    for lab,row in zip(labs,result['rows'],strict=True):
        lab['video_sha256']=row['video_sha256']
    rows=[event for i,row in enumerate(labelled(result,labs)) for event in describe(row,streams,i)]
    report=dict(diagnostic_only=True,scope='E19 wrong target, historical event-only annotations',
                limits='Prior overlap within 0.4 s is not proof of an ID switch. Other people have no identity truth.',
                counts={level:{k:Counter(str(r[k]) for r in rows if r['level']==level)
                               for k in ('target_state','prior_match','branch','reason')}
                        for level in ('yellow','red')},rows=rows)
    (OUT/'E19_wrong_target_diagnostics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['counts'])


if __name__=='__main__':
    main()
