"""E23d. Keep only consistent-water additions from the exact E23c samples. No resampling."""
import argparse,json,statistics,time
from collections import Counter
import torch
from run_v3 import O,read,sha,call
from v3_ssl_expand import probe,P
from v3_context_audit import audit,OUT


def filtered(pack,n,labels):
    keys=['sources','track_ids','frames','clips']
    if not all(len(pack[k])==len(pack['features']) for k in keys):raise ValueError('bad window count')
    keep=list(range(n))
    for j in range(n,len(pack['clips'])):
        g=pack['clips'][j]
        if g in pack['validation_groups']:raise ValueError('changed validation slot')
        key=(g.removeprefix('dvids:'),pack['track_ids'][j],pack['frames'][j][0])
        if labels[key]=='consistent_water':keep.append(j)
    if len(keep)==n:raise ValueError('empty addition')
    out=dict(pack,features=pack['features'][keep])
    for k in keys:out[k]=[pack[k][i] for i in keep]
    out['source_groups']=sorted(set(out['clips']))
    counts=Counter(g for g in out['clips'] if g not in out['validation_groups'])
    if len(counts)<7 or max(counts.values())>.15*sum(counts.values()):raise ValueError('imbalanced')
    return out


def run(seed):
    torch.set_num_threads(2)
    audit()
    ctx=OUT/'context.json'
    labels={(r['uid'],r['track'],r['first']):r['context'] for r in read(ctx)['rows']}
    folder=P/'E23d'/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    b,c=[P/exp/str(seed) for exp in ('E23b','E23c')]
    trials=[]
    for t in read(c/'report.json')['folds']:
        i=t['fold']
        name=f'fold{i}.pt'
        base=torch.load(b/name,weights_only=True)
        pack=torch.load(c/name,weights_only=True)
        n=len(base['clips'])
        if not torch.equal(base['features'],pack['features'][:n]) or any(
                base[k]!=pack[k][:n] for k in ('frames','track_ids','sources','clips')):
            raise ValueError('modified baseline')
        data=filtered(pack,n,labels)
        data['code']=dict(data['code'],filter=sha(__file__),context=sha(ctx))
        dest=folder/name
        if dest.exists():
            old=torch.load(dest,weights_only=True)
            if not torch.equal(old.pop('features'),data['features']) or old!={k:v for k,v in data.items() if k!='features'}:
                raise ValueError('changed inputs')
        else:torch.save(data,dest)
        target=dest.with_suffix('.pth')
        if not target.exists():
            start=time.monotonic()
            call('pretrain_motion_tcn','--encoder','surface','--out',target,'--data',dest,'--device','cpu',
                 '--epochs',18,'--seed',seed)
            target.with_suffix('.seconds').write_text(str(time.monotonic()-start))
        model=torch.load(target,weights_only=True)
        history=read(target.with_suffix('.json'))
        if (model['data_sha256']!=sha(dest) or model['validation_groups']!=base['validation_groups']
            or len(history['validation_loss'])!=18 or history['seed']!=seed or model['loss']!=history['best']):
            raise ValueError('invalid checkpoint')
        score=probe(model,base).mean().item()
        trials.append(dict(fold=i,previous=t['previous'],expanded=t['expanded'],filtered=score,
            extra=len(data['clips'])-n,checksum=sha(target),input_sha256=sha(dest),
            seconds=float(target.with_suffix('.seconds').read_text())))
    summary=dict(seed=seed,diagnostic_only=True,supervised=0,blind=0,parent='E23c',context=sha(ctx),
        variable='filter additions for consistent water context without replacement',
        hypothesis='Reducing irrelevant context improves motion prediction on unchanged E23b probes',
        extract_report_sha256=sha(OUT/'report.json'),metric='standardized next-step MAE',
        improved_folds=sum(r['filtered']<r['previous'] for r in trials),
        **{k:statistics.mean(r[k] for r in trials) for k in ('previous','expanded','filtered')})
    (folder/'report.json').write_text(json.dumps(dict(**summary,folds=trials),indent=2,allow_nan=False))
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=(42,123,2026),default=42)
    run(p.parse_args().seed)
