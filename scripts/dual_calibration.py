"""OOF reliability measurements only. Do not install fitted parameters at inference."""
from prepare_dual import O,read,sha
import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
import subprocess
import sys
import torch
from scripts.train_video_clip_head import evaluate_scale_oof
from scripts.eval_tcn_group_oof import assign_group_folds


def reliability(y,p):
    bins=[]
    for i in range(10):
        idx=np.minimum((p*10).astype(int),9)==i
        if idx.any():
            bins.append(dict(bin=i,count=int(idx.sum()),confidence=float(p[idx].mean()),observed=float(y[idx].mean())))
    return dict(bins=bins,brier=float(np.mean((p-y)**2)),
                ece=sum(b['count']*abs(b['confidence']-b['observed']) for b in bins)/len(y))


def assess(g,y,z):
    y,z=np.asarray(y),np.asarray(z)
    def fit(m):
        def loss(theta):
            t,b=theta
            a=z[m]/t+b
            return np.mean(np.logaddexp(0,a)-y[m]*a)+.001*b*b
        result=minimize(loss,[1,0],bounds=[(1,4),(-3,3)])
        if not result.success:
            raise ValueError(result.message)
        return result.x.tolist()
    folds,k=assign_group_folds(g,y.tolist(),5)
    out=np.zeros(len(y))
    for i in range(k):
        val=np.array([folds[j]==i for j in g])
        t,b=fit(~val)
        out[val]=expit(z[val]/t+b)
    return dict(before=reliability(y,expit(z)),after=reliability(y,out),
                proposed_temperature_bias=fit(slice(None)),folds=k)


if __name__=='__main__':
    results=dict(diagnostic_only=True,method='cross-fit over saved OOF logits, not nested model validation')
    for name in ('surface','aerial'):
        spec=read(O/(name+'_oof.run.json'))['spec']
        out=O/(name+'_logits.json')
        if not out.exists():
            cmd=spec.get('cmd') or []
            if not cmd or len(cmd)<2:
                raise ValueError('invalid OOF command spec')
            allowed_script=(Path(__file__).resolve().parent/'eval_tcn_group_oof.py').resolve()
            script_path=Path(cmd[0]).resolve()
            if script_path!=allowed_script:
                raise ValueError(f'disallowed calibration command script: {cmd[0]}')
            subprocess.run([sys.executable,str(script_path),*cmd[1:-1],str(out)],check=True)
        data=read(out)
        results[name]=assess(data['heldout_groups'],data['heldout_labels'],data['heldout_logits'])
    cache=O/'video.pt'
    if sha(cache)!=read(O/'video_oof.json')['cache_sha256']:
        raise ValueError('changed cache')
    d=torch.load(cache,weights_only=False,map_location='cpu')
    x=np.concatenate([d[k] for k in ('X_sw22','X_sw16','X_r222')],axis=1).astype(np.float32)
    z,_,_,_=evaluate_scale_oof(x,np.asarray(d['y']),d['g'],d['v'],wd=.40,pair_w=.6,steps=400,lr=.05,device='cpu')
    results['semantic']=assess(d['g'],d['y'],z)
    (O/'calibration.json').write_text(json.dumps(results,indent=2))
