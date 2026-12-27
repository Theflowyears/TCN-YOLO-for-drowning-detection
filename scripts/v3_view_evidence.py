"""Check E35 artifacts and keep original source indices for the suspect alert."""
from pathlib import Path
import json

from run_v3 import O,ROOT,read,sha,CFG

BASE=O/'tracking/crane'
DIR=BASE/'before_tracking'


def trace(graded,evidence,start):
    scores={(x['frame'],x['track']):x for x in evidence}
    events=[]
    for event in graded['events']:
        if event['level']!='red':
            continue
        rows=[]
        for obs in graded['observations']:
            if (obs['track']!=event['track'] or obs['frame']>event['frame']
                    or obs['event']!=event['event'] or obs['motion_id'] is None):
                continue
            a=scores[obs['frame'],obs['motion_id']]
            if obs['box']!=a['box']:
                raise ValueError('alert box mismatch')
            rows.append(dict(source_frame=start+obs['frame'],box=a['box'],
                             surface=a['surface'],aerial=a['aerial'],motion=obs['motion'],
                             verified=obs['verified'],match=obs['match'],solo_votes=obs['solo_votes'],
                             fast_votes=obs['fast_votes'],reliability=a['reliability']))
        if not rows or rows[-1]['source_frame']!=event['frame']+start:
            raise ValueError('missing red trigger')
        events.append(dict(event=event,source_frame=start+event['frame'],trace=rows))
    return events


def verify():
    plan=read(DIR/'plan.json')
    report=read(DIR/'report.json')
    control=read(DIR/'controls.json')
    if (plan['code']!=sha(ROOT/'scripts/v3_view_filter.py') or plan['parent']!=sha(BASE/'report.json')
        or control['code']!=sha(ROOT/'scripts/v3_view_controls.py') or plan['config']!=sha(CFG)
        or control['config']!=plan['config'] or report['plan']!=sha(DIR/'plan.json')
        or control['parent']!=report['plan'] or any(sha(ROOT/p)!=h for p,h in plan['dependencies'].items())
        or any(not r['diagnostic_only'] or r['selected'] for r in (plan,control,report))):
        raise ValueError('different E35 inputs')
    hashes={name:sha(DIR/name) for name in ['plan.json','report.json','controls.json']}
    alerts={}
    for arm in ('raw','contrast'):
        replay=DIR/(arm+'.json')
        row,=read(replay)['rows']
        result=report['arms'][arm]
        if result['replay']!=sha(replay):
            raise ValueError('different E35 replay')
        hashes[replay.name]=sha(replay)
        for branch in ('motion','semantic'):
            path=DIR/(arm+'_'+branch+'.json')
            if sha(path)!=result['branches'][branch]['digest']:
                raise ValueError('different E35 tracking evidence')
            hashes[path.name]=sha(path)
        motion,=read(DIR/(arm+'_motion.json'))['rows']
        alerts[arm]=trace(row['graded'],motion['evidence'],read(BASE/'source.json')['start'])
    return dict(code=sha(Path(__file__)),hashes=hashes,alerts=alerts,diagnostic_only=True,selected=False,
                approved_frames=0,blind=0,decision='reject: new unconfirmed red on contrast and reduced motion support')


def files():
    if not (DIR/'report.json').exists():
        return []
    path=DIR/'review.json'
    if not path.exists() or read(path)!=verify():
        raise ValueError('missing or stale E35 review')
    return [path,*(DIR/n for n in ['plan.json','report.json','controls.json','raw.json','contrast.json'])]


if __name__=='__main__':
    report=verify()
    target=DIR/'review.json'
    if not target.exists():
        with target.open('x',encoding='utf8') as fp:
            json.dump(report,fp,indent=2)
    print(len(files()),report['decision'])
