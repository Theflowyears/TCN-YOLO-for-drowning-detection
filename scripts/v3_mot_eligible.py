"""Only eligible alternatives can create assignment ambiguity. Do not change the frozen tracker."""
from unittest.mock import patch
from collections import Counter
import numpy as np
import cv2
from v3_mot_tracking import OUT,ROOT,read,sha,dump,plan,annotations,evaluate,summary
import drone_rescue.tracking.v3 as tracker

ASSIGN=tracker._assign
AMBIGUOUS=tracker._ambiguous


def eligible_assign(tracks,candidates,**kwargs):
    cap=.35 if kwargs.get('recover') else .50 if kwargs.get('weak') else .55
    def restricted(costs,i,j):
        return AMBIGUOUS(np.where(costs<=cap,costs,tracker.INF),i,j)
    with patch.object(tracker,'_ambiguous',restricted):
        return ASSIGN(tracks,candidates,**kwargs)


def run():
    cv2.setNumThreads(1)
    folder=OUT/'eligible'
    folder.mkdir(exist_ok=True)
    pilot=plan(annotations())
    current=read(OUT/'progress.json')
    scores={k:{s:Counter() for s in ('K5','eligible')} for k in ('motion','semantic')}
    records=[]
    for clip in pilot['clips']:
        uid=str(clip['video'])
        if uid not in current['clips']:continue
        for branch in scores:
            path=OUT/f'{uid}_{branch}.json'
            original=read(path)
            if sha(path)!=current['clips'][uid]['arms'][branch]['digest']:raise ValueError('wrong inputs')
            key=dict(code=sha(__file__),source=sha(path),tracker=sha(ROOT/'src/drone_rescue/tracking/v3.py'))
            dest=folder/path.name
            if not dest.exists():
                with patch.object(tracker,'_assign',eligible_assign):
                    trial=evaluate(clip,original['rows'])
                if trial['K0']!=original['counts']['K0']:raise ValueError('control drift')
                dump(dest,dict(key=key,trial=trial['K5']))
            saved=read(dest)
            if saved['key']!=key:raise ValueError('changed experiment')
            control=original['counts']['K5']
            scores[branch]['K5'].update(control)
            scores[branch]['eligible'].update(saved['trial'])
            records.append(dict(video=uid,branch=branch,changed=control!=saved['trial'],sha256=sha(dest)))
            print(uid,branch,control!=saved['trial'],flush=True)
    report=dict(diagnostic_only=True,approved_frames=0,blind=0,code=sha(__file__),evaluated=len(records)//2,
                expected=len(pilot['clips']),rows=records,variable='remove infeasible alternatives from ambiguity check only',
                scores={b:{s:summary(c) for s,c in arms.items()} for b,arms in scores.items()})
    dump(folder/'progress.json',report)


if __name__=='__main__':
    run()
