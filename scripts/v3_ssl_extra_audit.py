"""Replay frozen E23e checkpoints and report paired probe errors by held-out source."""
from collections import defaultdict
from statistics import mean
import torch
from v3_ssl_extra import OUT,INTAKE,screened
from v3_split import protected
from v3_ssl_expand import P,augment,probe
from v3_sources import dump
from run_v3 import read,sha


def audit():
    torch.set_num_threads(2)
    additions=screened(protected())
    pairs=defaultdict(list)
    trials=[]
    for seed in (42,123,2026):
        folder=OUT/str(seed)
        report=read(folder/'report.json')
        if (report['intake']!=sha(INTAKE) or report['seed']!=seed or
            sorted(r['fold'] for r in report['folds'])!=list(range(5)) or
            any(sha(p)!=h for p,h in report['code'].items())):raise ValueError('invalid trial')
        for trial in report['folds']:
            i=trial['fold']
            def load(exp):
                d=P/exp/str(seed)
                entry=next(t for t in read(d/'report.json')['folds'] if t['fold']==i)
                path=d/f'fold{i}.pt'
                model=path.with_suffix('.pth')
                if sha(path)!=entry['input_sha256'] or sha(model)!=entry['checksum']:raise ValueError('changed experiment')
                data=torch.load(path,weights_only=True)
                enc=torch.load(model,weights_only=True)
                if enc['data_sha256']!=sha(path) or enc['validation_groups']!=data['validation_groups']:
                    raise ValueError('encoder mismatch')
                return data,enc
            base,_=load('E23b')
            old,a=load('E23d')
            new,b=load('E23e')
            expected=augment(old,additions)
            if (not torch.equal(expected['features'],new['features']) or
                any(expected[k]!=new[k] for k in ('sources','clips','track_ids','frames','validation_groups'))):
                raise ValueError('changed samples')
            held=base['validation_groups']
            if any(p['validation_groups']!=held for p in (old,new)):raise ValueError('changed holdout')
            before,after=probe(a,base),probe(b,base)
            if abs(before.mean().item()-trial['previous'])>1e-7 or abs(after.mean().item()-trial['expanded'])>1e-7:
                raise ValueError('probe mismatch')
            sources=[g for g in base['clips'] if g in held]
            for g,x,y in zip(sources,before.tolist(),after.tolist(),strict=True):
                pairs[g].append((x,y))
            trials.append(dict(seed=seed,fold=i,old=before.mean().item(),new=after.mean().item()))
    rows=[]
    for g,values in pairs.items():
        old,new=map(mean,zip(*values))
        rows.append(dict(group=g,windows=len(values)//3,old=old,new=new,delta=new-old))
    old,new=[mean(t[k] for t in trials) for k in ('old','new')]
    result=dict(diagnostic_only=True,supervised=0,blind=0,old=old,new=new,relative_change=new/old-1,
                improved=sum(t['new']<t['old'] for t in trials),groups=len(rows),
                improved_groups=sum(r['delta']<0 for r in rows),trials=trials,
                rows=sorted(rows,key=lambda x:-x['delta']),decision='retain_E23d' if new>=old else 'diagnostic_only')
    dump(OUT/'audit.json',result)
    print({k:v for k,v in result.items() if k not in ('rows','trials')},result['rows'][:3])


if __name__=='__main__':audit()
