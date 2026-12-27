"""Compare fresh video inference with saved branch observations, without tuning."""
import gc
from pathlib import Path
import torch
import json
from run_dual import read, O, join, DualPolicy, extract, digest
from dual_infer import inputs, read_manifest


def verify():
    cfg=read('configs/dual_v2.json')
    source=inputs(read_manifest(Path('outputs/joint/maritime-waterborne-rescue-diagnostic.json'),graded=True))
    new,old={},{}
    result=dict(config=digest(cfg),clips=[],runtime={})
    for branch in ('motion','semantic'):
        old[branch]=read(O/(branch+'.jsonl.cache'))
        raw=old[branch]
        if raw['checksum']!=digest(raw['rows']) or raw['weights']!=digest(cfg[branch]) or inputs(raw['rows'])!=source:
            raise ValueError('inputs changed')
        # Compare at the JSON wire boundary. In-memory xyxy tuples decode as lists.
        fresh=extract(cfg,branch,source)
        new[branch]=json.loads(json.dumps(fresh,allow_nan=False))
        result.setdefault('evidence',{})[branch]=dict(
            fresh=digest(fresh['rows']),cached=raw['checksum'])
        result['runtime'][branch]={k:v for k,v in new[branch].items() if k!='rows'}
        gc.collect()
        torch.cuda.empty_cache()
    policy=DualPolicy(**cfg['policy'])
    for i in range(len(source)):
        a,b=[join(d['motion']['rows'][i],d['semantic']['rows'][i],policy) for d in (new,old)]
        details={}
        for name in ('motion_result','semantic_result','graded'):
            x,y=a[name],b[name]
            pairs=list(zip(x['observations'],y['observations'],strict=True))
            aligned=all(all(u[k]==v[k] for k in ('frame','track','box','motion_id','semantic_id','level','match'))
                        for u,v in pairs)
            diff=max((abs(u['risk']-v['risk']) for u,v in pairs),default=0)
            details[name]=dict(aligned=aligned,max_diff=diff,events_equal=x['events']==y['events'],count=len(pairs))
        result['clips'].append(details)
    result['passed']=all(d['aligned'] and d['max_diff']<=1e-4 and d['events_equal']
        for clip in result['clips'] for d in clip.values())
    (O/'direct_parity.json').write_text(json.dumps(result,indent=2))
    print('passed',result['passed'])
    if not result['passed']:
        raise SystemExit(2)


if __name__=='__main__':
    verify()
