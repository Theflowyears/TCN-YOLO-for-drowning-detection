"""Historical regression and ablations. No tuning, no blind input."""
import json
import sys
from collections import Counter
from pathlib import Path
from run_dual import O,read,sha,replay,metrics,labelled,score
from dual_infer import digest,read_manifest,inputs
from prepare_dual import V
from drone_rescue.inference.cooperation import make_track_gate,pose_adjusted_risk,SignalGate
from drone_rescue.evaluation.graded import Policy
from scripts.calibrate_graded import grade
from scripts.assess_graded import event_diagnostics


def controlled():
    a,b=[read(V/k/'replay.json') for k in ('diag_calibrated','calibrated_video')]
    result={}
    for split in ('val','test'):
        for variant in ('original_motion','video'):
            rows=[]
            for x,y in zip(a['traces'][split],b['traces'][split],strict=True):
                if (x['video_sha256'],x['start_frame'])!=(y['video_sha256'],y['start_frame']):
                    raise ValueError('different video')
                gates,signals={},{}
                obs=[]
                for i,j in zip(x['evidence'],y['evidence'],strict=True):
                    if any(i[k]!=j[k] for k in ('frame','track','box','time','confidence')):
                        raise ValueError('different detection')
                    k=i['track']
                    if k not in gates:
                        gates[k]=make_track_gate(.18,.85)
                        signals[k]=SignalGate()
                    m=i if variant=='original_motion' else j
                    d=gates[k].update(i['time'],i['box'],i['confidence'],m['window'],m['latest'],verified=j['verified'])
                    risk=pose_adjusted_risk(signals[k],i['time'],j['raised'],d,.85)
                    obs.append(dict(j,reason=d.reason,risk=risk,action=d.action))
                rows.append(dict(y,evidence=obs))
            result[split+'_'+variant]=grade(rows,Policy(**b['policy']))
    return result


def run():
    cfg=read('configs/dual_v2.json')
    path=Path('outputs/joint/maritime-waterborne-rescue-diagnostic.json')
    manifest=read_manifest(path,graded=True)
    data={k:read(O/(k+'.jsonl.cache')) for k in ('motion','semantic')}
    pred=replay(cfg,data)
    labels=read(path)
    for d,r in zip(labels,manifest,strict=True):
        d['video_sha256']=r['video_sha256']
    rows=labelled(pred,labels)
    report=dict(diagnostic_only=True,selected=False,controlled=controlled(),
        runtime={k:dict(seconds=d['seconds'],peak_bytes=d['peak_bytes'],observations=sum(len(r['evidence']) for r in d['rows']))
                 for k,d in data.items()},config_sha256=sha('configs/dual_v2.json'),
        inputs={k:d['checksum'] for k,d in data.items()},overall=score(pred,labels))
    for split in ('val','test'):
        ids=[i for i,r in enumerate(manifest) if r['split']==split]
        report[split]=score(dict(rows=[pred['rows'][i] for i in ids]),[labels[i] for i in ids])
    report['without_vessel']=score(replay(cfg,data,False),labels)['graded']
    details=[]
    for p,r in zip(pred['rows'],rows,strict=True):
        p['diagnostics']=list(event_diagnostics(r,dict(confirm=cfg['policy']['solo'])))
        details.extend(p['diagnostics'])
    report['events']=details
    report['association']=Counter(o['match'] for r in rows for o in r['graded']['observations'])
    report['red_reasons']=Counter(e['reason'] for r in rows for e in r['graded']['events'] if e['level']=='red')
    report['review_requests']=sum(o['review_requested'] for r in rows for o in r['graded']['observations'])
    report['parity']=[]
    for k in data:
        alone=replay(cfg,{k:data[k]})
        for a,b in zip(alone['rows'],pred['rows'],strict=True):
            if a[k+'_result']!=b[k+'_result']:
                raise ValueError('branch dependence')
    for i,(a,b) in enumerate(zip(pred['rows'],replay(cfg,data)['rows'],strict=True)):
        if a['graded']!=b['graded']:
            raise ValueError('unstable replay')
        report['parity'].append(dict(index=i,observations=len(a['graded']['observations']),equal=True))
    for name,obj in [('review',pred),('report',report)]:
        (O/(name+'.json')).write_text(json.dumps(obj,allow_nan=False))
    print(report['runtime'])
    for key in ['val','test','overall']:
        print(key,{k:[(n['hits'],n['false_alerts']) for n in m.values()] for k,m in report[key].items()})


if __name__=='__main__':
    run()
