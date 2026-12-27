"""V3 research inference. No labels passed to either scorer."""
import gc,json,time,sys
from pathlib import Path
import numpy as np
import torch
from dual_infer import read,inputs,extract,verify,digest,sha,read_manifest
from run_dual import sources

O=Path('outputs/experiments/dual_v3')
V=O.with_name('dual_v2')
CFG=Path('configs/dual_v3.json')

def plain(obj):
    if isinstance(obj,(np.generic,np.ndarray)):
        return obj.tolist()
    raise TypeError(str(type(obj)))

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,default=plain,allow_nan=False)

def contract(cfg):
    if (cfg['schema_version']!=3 or cfg['architecture']!='independent_motion_video'
            or cfg['sample_hz']!=10 or cfg['tracking'] not in ('Ktime','K1','K2','K3','K4','K5')
            or cfg['features'] not in ('motion32_mask_v3','motion32_mask_v3_seams','motion32_mask_v3_anchor') or cfg['strategy']!='tcn_primary_v3'
            or cfg.get('diagnostic_only') is not True):
        raise ValueError('invalid V3 research configuration')
    return dict(cfg,schema_version=2)

def infer(cfg,items,folder,branches=('motion','semantic'),device='cuda:0'):
    legacy=contract(cfg)
    sources_used=[Path('scripts/dual_infer.py'),Path(__file__),*sorted(Path('src/drone_rescue').rglob('*.py'))]
    code={p.name+str(p.parent.name):sha(p) for p in sources_used}
    result={}
    for k in branches:
        verify(legacy,k)
        for r in items:
            if sha(r['video'])!=r['video_sha256']:
                raise ValueError('changed input')
        features='motion32_mask_v3' if k=='semantic' else cfg['features']
        key=digest([cfg[k],cfg['tracking'],features,items,device,code])
        target=folder/(k+'.json')
        if target.is_file():
            data=read(target)
            if data['key']!=key or data['checksum']!=digest(data['rows']):
                raise ValueError('cache changed, allocate new experiment')
        else:
            def save(i,row):
                p=folder/'parts'/f'{k}-{i}.json'
                if not p.exists():
                    write(p,dict(key=key,row=row))
            raw=extract(legacy,k,items,device,stage=cfg['tracking'],save=save)
            data=json.loads(json.dumps(raw,default=plain,allow_nan=False))
            data.update(key=key,code=code,weights=digest(cfg[k]),checksum=digest(data['rows']),device=device)
            write(target,data)
        result[k]=data
        gc.collect()
        torch.cuda.empty_cache()
    return result

if __name__=='__main__':
    cfg=read(CFG)
    items=inputs(read_manifest(Path('outputs/joint/maritime-waterborne-rescue-diagnostic.json'),graded=True))
    infer(cfg,items,O/'tracking'/sys.argv[1])
