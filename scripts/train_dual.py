"""Diagnostic T0 and shared semantic head. No development or blind examples."""
from prepare_dual import O, V, sha, read
import time
import json
import random
import sys
import subprocess
import torch
import numpy as np
from collections import defaultdict
from pathlib import Path


def limit(groups):
    idx = defaultdict(list)
    for i,g in enumerate(groups):
        idx[g].append(i)
    n=len(groups)
    while n and max(map(len,idx.values())) > .15*n:
        cap=int(.15*n)
        n=sum(min(cap,len(a)) for a in idx.values())
        if not n:
            raise ValueError('not enough source groups')
        if max(min(cap,len(a)) for a in idx.values()) <= .15*n:
            break
    rng=random.Random(42)
    return sorted(i for a in idx.values() for i in rng.sample(a,min(len(a),int(.15*n))))


def subset(data, ids, n):
    if "lengths" in data:
        data=data.copy()
        for key in ("features","frame_y"):
            parts=data[key].split(data["lengths"].tolist())
            data[key]=torch.cat([parts[i] for i in ids])
    return {k:(a[ids] if torch.is_tensor(a) or isinstance(a,np.ndarray) else [a[i] for i in ids])
            if isinstance(a,(np.ndarray,list,tuple,torch.Tensor)) and len(a)==n else a for k,a in data.items()}


def run(name,cmd,inputs,outputs):
    import hashlib
    spec=dict(cmd=cmd,inputs={str(p):sha(p) for p in inputs},code={str(p):sha(p) for d in ['scripts','src']
              for p in Path(d).rglob('*.py') if p.name in ('train_paired_motion.py','eval_tcn_group_oof.py','train_video_clip_head.py','train_dual.py','tcn.py','calibration.py','video_clip.py')},
              seed=42,diagnostic_only=True)
    dest=O/(name+'.run.json')
    if dest.exists():
        prev=read(dest)
        if prev['spec']==spec and prev['outputs']=={str(p):sha(p) for p in outputs}:
            return
        raise ValueError('changed inputs or outputs, allocate new run')
    start=time.monotonic()
    with (O/(name+'.log')).open('w') as f:
        subprocess.run([sys.executable,'-u',*map(str,cmd)],stdout=f,stderr=subprocess.STDOUT,check=True)
    dest.write_text(json.dumps(dict(spec=spec,elapsed=time.monotonic()-start,
                                   outputs={str(p):sha(p) for p in outputs}),indent=2))


if __name__=='__main__':
    d=torch.load(O/'motion.pt',weights_only=True)
    for view in ['surface','aerial']:
        meta=read(V/'heads'/f'{view}_tcn_v6.json')
        idx=[i for i,w in enumerate(d['views']) if w==view]
        ids=[idx[j] for j in limit([d['groups'][i] for i in idx])]
        path=O/(view+'.pt')
        torch.save(subset(d,ids,len(d['views'])),path)
        common=['--features',str(path),'--no-initial','--device','cpu','--branch',view,
                '--relative-kin-std' if view=='surface' else '--relative-kin','--no-perturb',
                '--lr',str(meta['learning_rate'])]
        for key in ['epochs','layers','hidden_dim','pos_weight','weight_decay','label_smoothing','dropout']:
            common.extend(['--'+key.replace('_','-'),str(meta[key])])
        out=O/(view+'.pth')
        run(view,['scripts/train_paired_motion.py',*common,'--calibrate-temperature','--out',str(out)],[path],[out])
        print(view,len(ids),flush=True)
    for view in ['surface','aerial']:
        spec=read(O/(view+'.run.json'))['spec']['cmd']
        args=spec[1:spec.index('--calibrate-temperature')]
        out=O/(view+'_oof.json')
        run(view+'_oof',['scripts/eval_tcn_group_oof.py',*args,'--out',str(out)],[O/(view+'.pt')],[out])
        print(view,read(out)['overall'],flush=True)
    d=torch.load(O/'semantic.pt',weights_only=False)
    ids=limit(d['g'])
    torch.save(subset(d,ids,len(d['g'])),O/'video.pt')
    run('video',['scripts/train_video_clip_head.py','--cache',str(O/'video.pt'),'--oof-out',str(O/'video_oof.json'),
                 '--surface-out',str(O/'shared.pth'),'--device','cpu'],[O/'video.pt'],[O/'shared.pth',O/'video_oof.json'])

