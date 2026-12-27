"""Reconstruct folds and verify the entire diagnostic cohort after reload."""
import statistics
import torch
from v3_ssl_disjoint import DEST,inputs,subset,evaluate,protected,dump,sha,read


def verify():
    torch.set_num_threads(2)
    plan=read(DEST/'plan.json')
    data,parts,dates,excluded,n=inputs(protected())
    if (plan['code']!=data['code'] or plan['parts']!=list(map(sorted,parts)) or plan['dates']!=dates
        or plan['excluded']!=excluded or plan['added_windows']!=n or plan['frames']!=16*len(data['clips'])):
        raise ValueError('plan drift')
    report=DEST/'summary.json'
    digest=sha(report)
    results=read(report)
    if results['plan']!=sha(DEST/'plan.json') or [t['seed'] for t in results['trials']]!=[42,123,2026]:
        raise ValueError('incomplete experiments')
    files={}
    means=[]
    gains={g:[] for g in dates}
    for t in results['trials']:
        seed=t['seed']
        if [r['fold'] for r in t['folds']]!=list(range(5)):
            raise ValueError('missing fold')
        collected={'trained':{},'initial':{}}
        for i,r in enumerate(t['folds']):
            path=DEST/str(seed)/f'fold{i}.pth'
            cache=path.with_suffix('.pt')
            if sha(path)!=r['checksum'] or sha(cache)!=r['input_sha256']:
                raise ValueError('weight or training cache changed')
            files[path.relative_to(DEST).as_posix()]=r['checksum']
            outer=parts[i]
            inner=parts[(i+1)%5]
            train=subset(data,outer,inner)
            test=subset(data,inner,outer)
            saved=torch.load(cache,weights_only=True)
            if not torch.equal(saved.pop('features'),train['features']) or saved!={k:v for k,v in train.items() if k!='features'}:
                raise ValueError('incorrect training inputs')
            model=torch.load(path,weights_only=True)
            if (model['data_sha256']!=sha(cache) or model['validation_groups']!=sorted(inner)
                or model['train_groups']!=sorted(set(dates)-outer-inner)):
                raise ValueError('source mismatch')
            x=train['features'][[g not in inner for g in train['clips']]]
            from v3_ssl_disjoint import WaterMotionStdKinTCN
            net=WaterMotionStdKinTCN(hidden_dim=24,dilations=(1,2))
            net.fit_feature_norm(x)
            for k in ('feat_mean','feat_std'):
                torch.testing.assert_close(model['train_only_norm'][k],getattr(net,k))
            scores=evaluate(model,test,seed)
            for k,values in scores.items():
                if set(values)!=outer or values!=r[k]:
                    raise ValueError('score mismatch')
                collected[k].update(values)
        avg={k:statistics.mean(v.values()) for k,v in collected.items()}
        if avg!=t['means']:raise ValueError('wrong source average')
        means.append(avg)
        for g in dates:gains[g].append(collected['initial'][g]-collected['trained'][g])
    start,end=[statistics.mean(m[k] for m in means) for k in ('initial','trained')]
    if digest!=sha(report):raise ValueError('report changed')
    audit=dict(report=digest,code=sha(__file__),files=files,verified=len(files),diagnostic_only=True,
               initial=start,trained=end,relative_reduction=1-end/start,improved=sum(sum(v)>0 for v in gains.values()),
               recordings=len(gains),days=len(set(dates.values())),approved_frames=0,blind=0)
    dump(DEST/'verified.json',audit)
    print({k:v for k,v in audit.items() if k!='files'})


if __name__=='__main__':
    verify()
