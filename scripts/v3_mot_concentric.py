"""Test isolated, nearly concentric proposals before K5. No labels in suppression."""
from collections import Counter
import math
import time
import cv2
from v3_mot_tracking import OUT,DEST,ROOT,sha,read,dump,evaluate,summary
from v3_mot_verify import assignment
from drone_rescue.tracking.geometry import iou,centroid

DIR=OUT/'concentric'


def isolated_pairs(dets):
    near=[[] for _ in dets]
    for i,a in enumerate(dets):
        for j,b in enumerate(dets[:i]):
            if a['cls']==b['cls']==0 and iou(a['box'],b['box'])>=.25:
                near[i].append(j)
                near[j].append(i)
    for i,neighbors in enumerate(near):
        if len(neighbors)!=1:continue
        j=neighbors[0]
        if i>=j or len(near[j])!=1:continue
        a,b=dets[i],dets[j]
        boxes=[a['box'],b['box']]
        # Normalize each axis separately to avoid aspect-ratio-dependent proximity.
        dx,dy=[abs(u-v) for u,v in zip(*map(centroid,boxes))]
        width,height=[min(z[k+2]-z[k] for z in boxes) for k in (0,1)]
        if math.hypot(dx/width,dy/height)>.25 or a['c']==b['c']:continue
        yield (i,j) if a['c']>b['c'] else (j,i)


def filter_rows(rows):
    out=[]
    for row in rows:
        dets=row['detections']
        pairs=list(isolated_pairs(dets))
        drop={j for _,j in pairs}
        out.append(dict(id=row['id'],detections=[d for i,d in enumerate(dets) if i not in drop],pairs=pairs))
    return out


def check_pairs(clip,old,new):
    stats=Counter()
    changes=[]
    for f,a,b in zip(clip['frames'][::3],old,new,strict=True):
        if f['id']!=a['id'] or a['id']!=b['id']:raise ValueError('frame alignment')
        truth=f['people']
        before,after=[assignment(truth,s['detections']) for s in (a,b)]
        stats['lost']+=len(before-after)
        stats['gained']+=len(after-before)
        for i,j in b['pairs']:
            targets=[]
            for k in (i,j):
                score,person=max((iou(a['detections'][k]['box'],z),p) for p,z in truth.items())
                targets.append(person if score>=.3 else None)
            x,y=targets
            reason=('same' if x==y else 'different') if None not in targets else (
                    'none' if x==y else 'removed_only' if x is None else 'kept_only')
            stats[reason]+=1
            changes.append(dict(frame=f['id'],keep=i,drop=j,targets=targets,reason=reason))
    return dict(stats),changes


def run():
    cv2.setNumThreads(1)
    DIR.mkdir(exist_ok=True)
    manifest=DEST/'pilot.json'
    pilot=read(manifest)
    base=read(OUT/'report.json')
    large=OUT/'resolution960'
    if (base['manifest']!=sha(manifest) or read(OUT/'verified.json')['source']!=sha(OUT/'report.json')
        or read(large/'verified.json')['source']!=sha(large/'progress.json')):
        raise ValueError('unverified pilot')
    digests={(r['uid'],r['branch']):r['digest'] for r in read(large/'progress.json')['rows']}
    cfg=dict(code=sha(__file__),manifest=sha(manifest),base=sha(OUT/'report.json'),large=sha(large/'progress.json'),
             diagnostic_only=True,approved_frames=0,blind=0,tracker=sha(ROOT/'src/drone_rescue/tracking/v3.py'),
             evaluate=sha(ROOT/'scripts/v3_mot_tracking.py'),metrics=sha(ROOT/'scripts/v3_track_eval.py'),
             hypothesis='isolated concentric duplicates create identity competition and deferrals',
             variable='suppress lower score in isolated concentric pair before K5',
             gate='both scales and detectors: higher IDF1, no more switches, fragments or wrong restorations, no loss of recall, no conflicting pair or lost localization')
    plan=DIR/'plan.json'
    if plan.exists() and read(plan)!=cfg:raise ValueError('different experiment')
    dump(plan,cfg)
    for item in pilot['files']:
        if sha(DEST/'frames'/f"{item['id']}.jpg")!=item['sha256']:raise ValueError('frame changed')
    report={}
    for size,folder in [(960,large),(640,OUT)]:
        for branch in ('motion','semantic'):
            records=[]
            for clip in pilot['clips']:
                uid=str(clip['video'])
                src=folder/f'{uid}_{branch}.json'
                expected=digests[uid,branch] if size==960 else base['clips'][uid]['arms'][branch]['digest']
                if sha(src)!=expected:raise ValueError('changed detections')
                frozen=read(src)
                path=DIR/f'{size}_{src.name}'
                key=dict(plan=sha(plan),source=expected)
                if not path.exists():
                    start=time.monotonic()
                    filtered=filter_rows(frozen['rows'])
                    counts,changes=check_pairs(clip,frozen['rows'],filtered)
                    trial=evaluate(clip,filtered)['K5'] if changes else frozen['counts']['K5']
                    dump(path,dict(key=key,uid=uid,day=clip['day'],before=frozen['counts']['K5'],
                         after=trial,pairs=counts,changes=changes,seconds=time.monotonic()-start))
                row=read(path)
                if row['key']!=key:raise ValueError('stale result')
                records.append(row)
            a,b,c=[sum((Counter(r[k]) for r in records),Counter()) for k in ('before','after','pairs')]
            old,new=summary(a),summary(b)
            passing=(new['idf1']>old['idf1'] and new['hits']>=old['hits'] and
                     all(new[k]<=old[k] for k in ('idsw','fragments','wrong_restores')) and
                     not c['different'] and not c['lost'])
            name=f'{size}_{branch}'
            report[name]=dict(before=old,after=new,pairs=c,passed=passing,
                files={p.name:sha(p) for p in sorted(DIR.glob(f'{size}_*_{branch}.json'))})
            print(name,old,new,c,flush=True)
    dump(DIR/'report.json',dict(plan=sha(plan),scores=report,passed=all(r['passed'] for r in report.values()),
         diagnostic_only=True,approved_frames=0,blind=0))


if __name__=='__main__':
    run()
