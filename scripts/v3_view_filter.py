"""E35. Fixed E34 view-overlap screen, applied before K5. Diagnostic only."""
import gc
import json
from pathlib import Path
from unittest.mock import patch

import torch
import dual_infer
from drone_rescue.tracking.geometry import Detection
from v3_crane_audit import alerts,localize,overlaps_view,OUT,O,CFG,read,write,digest,sha,replay
from v3_infer import contract,inputs,plain
from v3_video import check_clock

DIR=OUT/'before_tracking'
BRANCHES=('motion','semantic')


def screen(detections):
    return [d for d in detections if d[2]!=0 or not overlaps_view(d[0])]


def run_branch(cfg,branch,stream,key,dest):
    source,=stream['rows']
    frames=source['tracking']
    clock=check_clock(source['video'],source['start_frame'],source['end_frame'])
    if (source['video_sha256']!=sha(Path(source['video'])) or clock['fps']!=source['fps']
            or clock['frames']!=source['frame_count'] or stream['device']!='cuda:0'):
        raise ValueError('source mismatch')
    expected=[(f['frame'],screen(f['detections'])) for f in frames]
    if not dest.exists():
        cursor=iter(expected)

        class Cached(dual_infer.JointScorer):
            def detect(self,images):
                return [[Detection(cls,tuple(box),conf) for box,conf,cls in next(cursor)[1]]
                        for image in images]

        with patch.object(dual_infer,'JointScorer',Cached):
            raw=dual_infer.extract(contract(cfg),branch,inputs([source]),stream['device'],stage=cfg['tracking'])
        if next(cursor,None) is not None:
            raise ValueError('incomplete extraction')
        raw=json.loads(json.dumps(raw,default=plain,allow_nan=False))
        raw.update(experiment=key,checksum=digest(raw['rows']),weights=stream['weights'])
        write(dest,raw)
        gc.collect()
        torch.cuda.empty_cache()
    result=read(dest)
    if result['experiment']!=key or digest(result['rows'])!=result['checksum']:
        raise ValueError('stale E35 trial')
    row,=result['rows']
    if (inputs([source])!=inputs([row]) or row['frame_count']!=source['frame_count']
            or row['fps']!=source['fps']):
        raise ValueError('clip mismatch')
    for ref,observed in zip(expected,row['tracking'],strict=True):
        if ref!=(observed['frame'],observed['detections']):
            raise ValueError('sample or proposal mismatch')
    return result


def summary(stream):
    r,=stream['rows']
    traces=r['tracking']
    return dict(localize(r),detections=sum(len(f['detections']) for f in traces),
                duplicate_suppressions=sum(f['duplicates'] for f in traces),
                uncertain=sum(len(f['uncertain']) for f in traces),
                track_ids=len({t['track'] for f in traces for t in f['tracks']}),
                temporal_ids=len({t['track'] for t in r['evidence']}))


def run():
    cfg=read(CFG)
    parent=read(OUT/'report.json')
    if (parent['config']!=sha(CFG) or parent['code']!=sha(Path('scripts/v3_crane_audit.py'))
            or cfg['tracking']!='K5'):
        raise ValueError('changed E34')
    plan=dict(diagnostic_only=True,selected=False,approved_frames=0,blind=0,
              variable='remove person proposals with IoU >= 0.80 to a full or 2x2 tiled view before tracking',
              hypothesis='tile-filling proposals cause repeated alerts and competition with small water targets',
              parent=sha(OUT/'report.json'),code=sha(Path(__file__)),config=sha(CFG),
              dependencies={str(p):sha(p) for p in [Path('scripts')/n for n in
                ('v3_video.py','dual_infer.py','v3_decisions.py','v3_infer.py')]+sorted(Path('src/drone_rescue').rglob('*.py'))})
    plan_path=DIR/'plan.json'
    if not plan_path.exists():
        write(plan_path,plan)
    if read(plan_path)!=plan:
        raise ValueError('stale plan')
    report={}
    for arm in ('raw','contrast'):
        branch_info=parent[arm]['files']
        candidates=[p.parent for p in (O/'videos').glob('*/joint/result.json') if sha(p)==branch_info['result']]
        if not candidates:
            raise ValueError('missing frozen '+arm)
        folder=candidates[0]
        if any(sha(folder/(b+'.json'))!=branch_info[b] for b in BRANCHES):
            raise ValueError('changed detector evidence')
        streams={b:read(folder/(b+'.json')) for b in BRANCHES}
        base=replay(cfg,streams)
        if base['rows']!=read(OUT/(arm+'.json'))['rows']:
            raise ValueError('changed original replay')
        filtered={}
        details={}
        for branch in BRANCHES:
            dest=DIR/(arm+'_'+branch+'.json')
            key=dict(plan=sha(plan_path),source=branch_info[branch])
            filtered[branch]=run_branch(cfg,branch,streams[branch],key,dest)
            details[branch]=dict(before=summary(streams[branch]),after=summary(filtered[branch]),
                                 digest=sha(dest),seconds=filtered[branch]['seconds'],peak=filtered[branch]['peak_bytes'])
        result=replay(cfg,filtered,check=False)
        result['experiment']='E35'
        result['clocks']=read(OUT/(arm+'.json'))['clocks']
        out=DIR/(arm+'.json')
        if not out.exists():
            write(out,result)
        if read(out)!=result:
            raise ValueError('different replay')
        report[arm]=dict(branches=details,before=alerts(base['rows'][0]['graded'])['counts'],
                         after=alerts(result['rows'][0]['graded'])['counts'],replay=sha(out))
        print(arm,report[arm]['before'],report[arm]['after'],flush=True)
    final=dict(plan=sha(plan_path),arms=report,diagnostic_only=True,selected=False)
    target=DIR/'report.json'
    if not target.exists():
        write(target,final)
    if read(target)!=final:
        raise ValueError('changed report')


if __name__=='__main__':
    run()
