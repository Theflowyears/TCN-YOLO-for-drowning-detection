"""Frozen temporal permutation check: move only valid feature vectors. Preserve missing slots."""
import json,statistics
import torch
from v3_underwater_probe import metrics,OUT,read,sha,split,WaterMotionStdKinTCN
from v3_sources import dump


def permute(x,m,seed):
    rng=torch.Generator().manual_seed(seed)
    shuffled=x.clone()
    for i,mask in enumerate(m):
        v=x[i,mask]
        shuffled[i,mask]=v[torch.randperm(len(v),generator=rng)]
    return shuffled


@torch.no_grad()
def audit():
    torch.set_num_threads(2)
    path=OUT/'index.pt'
    inv=read(OUT/'inventory.json')
    if inv['index_sha256']!=sha(path):raise ValueError('changed archive features')
    rows=torch.load(path,weights_only=True)['windows']
    x=torch.stack([r['x'] for r in rows])
    m=torch.stack([r['mask'] for r in rows])
    y=torch.tensor([r['endpoint'] for r in rows])
    if any(len(set(r['labels'])-{-100})!=1 for r in rows):
        raise ValueError('permutation only interpretable for constant labels')
    details=[]
    for seed in (42,123,2026):
        folder=OUT/str(seed)
        r=read(folder/'report.json')
        if (r['code']!=sha('scripts/v3_underwater_probe.py') or r['training_code']!=sha('scripts/train_paired_motion.py')
            or r['index_sha256']!=inv['index_sha256'] or r['seed']!=seed):raise ValueError('stale training run')
        for mode,result in r['conditions'].items():
            inputs=x.clone()
            if mode=='static':inputs[:,:,8:]=0
            shuffled=permute(inputs,m,seed)
            predictions={}
            for f in result['folds']:
                i=f['fold']
                weight=folder/f'{mode}_{i}.pt'
                if sha(weight)!=f['sha256']:raise ValueError('changed weights')
                model=torch.load(weight,weights_only=True)
                tr,va=split(rows,i)
                if model['train']!=tr or model['validation']!=va or not model['index_probe_only']:
                    raise ValueError('different split')
                net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2),dropout=.5).eval()
                net.load_state_dict(model['parameters'])
                ref=net(inputs[va],m[va])[0].softmax(-1)[:,1]
                altered=net(shuffled[va],m[va])[0].softmax(-1)[:,1]
                predictions.update(zip(va,zip(ref.tolist(),altered.tolist())))
            ids=sorted(predictions)
            expected=torch.tensor([j[1] for j in result['predictions']])
            p=torch.tensor([predictions[i] for i in ids])
            torch.testing.assert_close(p[:,0],expected,atol=1e-6,rtol=0)
            truth=y[ids]//2
            details.append(dict(seed=seed,condition=mode,ba=result['window']['ba'],auc=result['window']['auc'],
                                frame_ba=result['endpoint']['ba'],shuffled_ba=metrics(truth,p[:,1])['ba'],
                                changed=int(((p[:,0]>=.5)!=(p[:,1]>=.5)).sum())))
    summary={}
    for mode in ('scratch','transfer','static'):
        values=[r for r in details if r['condition']==mode]
        summary[mode]={k:statistics.mean(r[k] for r in values) for k in ('ba','auc','frame_ba','shuffled_ba','changed')}
        summary[mode]['std']=statistics.stdev(r['ba'] for r in values)
    report=dict(diagnostic_only=True,verified=len(details)*5,formal_frames=0,blind=0,
                limitation='Within UDDD train images, no known frame timing, session isolation or verified identities.',
                means=summary,trials=details,code=sha(__file__))
    dump(OUT/'summary.json',report)
    print(summary)


if __name__=='__main__':audit()
