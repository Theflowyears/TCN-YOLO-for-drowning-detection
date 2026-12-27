"""Matched intervention: change only coordinates, keep the same surviving confidence."""
from collections import Counter
import time
import cv2
from v3_mot_concentric import DIR,OUT,DEST,sha,read,dump,filter_rows,check_pairs,evaluate,summary
from v3_mot_exposure import influence

TRIAL=DIR/'mean'


def mean_rows(rows):
    filtered=filter_rows(rows)
    for row,trial in zip(rows,filtered,strict=True):
        source=row['detections']
        keep=dict(trial['pairs'])
        drops=set(keep.values())
        result=[]
        for i,d in enumerate(source):
            if i in drops:continue
            if i in keep:
                other=source[keep[i]]
                d=dict(d,box=[(x+y)*.5 for x,y in zip(d['box'],other['box'],strict=True)])
            result.append(d)
        trial['detections']=result
    return filtered


def run():
    cv2.setNumThreads(1)
    TRIAL.mkdir(exist_ok=True)
    plan=read(DIR/'plan.json')
    control=read(DIR/'report.json')
    if (control['plan']!=sha(DIR/'plan.json') or plan['code']!=sha('scripts/v3_mot_concentric.py')
        or plan['manifest']!=sha(DEST/'pilot.json') or plan['tracker']!=sha('src/drone_rescue/tracking/v3.py')
        or plan['metrics']!=sha('scripts/v3_track_eval.py') or plan['evaluate']!=sha('scripts/v3_mot_tracking.py')):
        raise ValueError('changed tracker or control')
    pilot=read(DEST/'pilot.json')
    for f in pilot['files']:
        if sha(DEST/'frames'/f"{f['id']}.jpg")!=f['sha256']:raise ValueError('changed input')
    key=dict(code=sha(__file__),parent=sha(DIR/'report.json'),diagnostic_only=True,approved_frames=0,blind=0,
             hypothesis='highest confidence alone can select the worse localization',
             variable='mean of matched coordinates only',gate=plan['gate'])
    path=TRIAL/'plan.json'
    if path.exists() and read(path)!=key:raise ValueError('changed experiment')
    dump(path,key)
    scores={}
    for arm,meta in control['scores'].items():
        size,branch=arm.split('_')
        records=[]
        for clip in pilot['clips']:
            uid=str(clip['video'])
            filename=f'{arm.split("_")[0]}_{uid}_{branch}.json'
            prior=read(DIR/filename)
            src=(OUT if size=='640' else OUT/'resolution960')/f'{uid}_{branch}.json'
            if (sha(DIR/filename)!=meta['files'][filename] or sha(src)!=prior['key']['source']
                or prior['key']['plan']!=control['plan']):raise ValueError('changed comparison')
            rows=read(src)['rows']
            start=time.monotonic()
            trial=mean_rows(rows)
            counts,changes=check_pairs(clip,rows,trial)
            if changes!=prior['changes']:raise ValueError('different pairing')
            old=prior['before']
            new=evaluate(clip,trial)['K5'] if changes else old
            records.append(dict(uid=uid,old=old,new=new,pairs=counts,seconds=time.monotonic()-start))
        a,b,c=[sum((Counter(r[k]) for r in records),Counter()) for k in ('old','new','pairs')]
        old,new=summary(a),summary(b)
        if old!=meta['before']:raise ValueError('different baseline')
        passed=(new['idf1']>old['idf1'] and new['hits']>=old['hits'] and
                all(new[k]<=old[k] for k in ('idsw','fragments','wrong_restores')) and
                not c['different'] and not c['lost'])
        impact=influence(records,{str(r['video']):r['day'] for r in pilot['clips']})
        scores[arm]=dict(before=old,after=new,passed=passed,pairs=c,records=records,impact=impact)
        print(arm,new,c,passed,flush=True)
    dump(TRIAL/'report.json',dict(plan=sha(path),scores=scores,passed=all(v['passed'] for v in scores.values()),
         diagnostic_only=True,approved_frames=0,blind=0))


if __name__=='__main__':
    run()
