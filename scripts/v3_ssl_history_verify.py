"""Reload the two encoders, validate tensors and re-score E23j without fitting."""
from pathlib import Path
import statistics
import torch
from v3_ssl_history import OUT,BASE,restore,sha,read,evaluate,dump
from v3_ssl_disjoint import DEST as ORIGINAL,WaterMotionStdKinTCN


def verify():
    torch.set_num_threads(2)
    path=OUT/'summary.json'
    summary=read(path)
    plan=read(OUT/'plan.json')
    context=read(OUT/'context.json')
    if (summary['plan']!=sha(OUT/'plan.json') or plan['code']!=sha(Path(__file__).with_name('v3_ssl_history.py'))
        or plan['context']!=sha(OUT/'context.json') or not summary['screening_complete']
        or plan['parent']!=sha(BASE/'summary.json') or context['code']!=sha(Path(__file__).with_name('v3_ssl_context.py'))):
        raise ValueError('unverified history inputs')
    trials=summary['trials']
    parent=read(BASE/'summary.json')
    folds=read(ORIGINAL/'plan.json')['parts']
    if [t['seed'] for t in trials]!=([42,123,2026] if trials[0]['passed'] else [42]):
        raise ValueError('screening plan mismatch')
    files={}
    for t in trials:
        seed=t['seed']
        source=next(s for s in parent['trials'] if s['seed']==seed)
        if [s['fold'] for s in t['folds']]!=list(range(5)):raise ValueError('fold missing')
        for i,row in enumerate(t['folds']):
            f=f"{seed}/fold{i}.pth"
            a,b=BASE/f,OUT/f
            for file,stats in ((a,source['folds'][i]),(b,row)):
                if sha(file)!=stats['checksum'] or sha(file.with_suffix('.pt'))!=stats['input_sha256']:
                    raise ValueError('changed weights or input')
            files[f]=row['checksum']
            initial,trained=[torch.load(p,weights_only=True) for p in (a,b)]
            before,after=[torch.load(p.with_suffix('.pt'),weights_only=True) for p in (a,b)]
            expected,n=restore(before,context['changes'],True)
            if n!=row['corrected_train'] or not torch.equal(expected['features'],after['features']):
                raise ValueError('unexpected context change')
            for field in ('clips','frames','track_ids','sources','validation_groups'):
                if before[field]!=after[field]:raise ValueError('changed allocation')
            val=folds[(i+1)%5]
            if (set(folds[i])&set(after['clips']) or after['validation_groups']!=val
                    or trained['train_groups']!=initial['train_groups'] or trained['validation_groups']!=val
                    or trained['data_sha256']!=row['input_sha256']):
                raise ValueError('wrong sources')
            net=WaterMotionStdKinTCN(hidden_dim=24,dilations=(1,2))
            net.fit_feature_norm(after['features'][[g not in val for g in after['clips']]])
            for k in ('feat_mean','feat_std'):
                torch.testing.assert_close(trained['train_only_norm'][k],getattr(net,k))
            # The adjacent E23h fold excludes exactly the validation day set of this fold.
            j=(i+1)%5
            probe=ORIGINAL/'42'/f'fold{j}.pt'
            if sha(probe)!=read(ORIGINAL/'summary.json')['trials'][0]['folds'][j]['input_sha256']:
                raise ValueError('test changed')
            test=torch.load(probe,weights_only=True)
            test['validation_groups']=folds[i]
            online,m=restore(test,context['changes'])
            if m!=row['corrected_probe']:raise ValueError('probe history mismatch')
            for k,model,pack in [('old',initial,online),('new',trained,online),('unmodified_test',trained,test)]:
                scores=evaluate(model,pack,seed)['trained']
                if scores!=row[k] or set(scores)!=set(folds[i]):raise ValueError('replay mismatch')
        for k,v in t['means'].items():
            if v!=statistics.mean(x for row in t['folds'] for x in row[k].values()):
                raise ValueError('incorrect average')
        wins=sum(statistics.mean(r['new'].values())<statistics.mean(r['old'].values()) for r in t['folds'])
        if wins!=t['wins'] or t['passed']!=(wins>=3 and t['means']['new']<t['means']['old']):
            raise ValueError('incorrect selection')
    averages={k:statistics.mean(t['means'][k] for t in trials) for k in ('old','new')}
    report=dict(summary=sha(path),code=sha(__file__),verified=len(files),means=averages,diagnostic_only=True,
                approved_frames=0,blind=0,added_frames=0,counts=context['counts'],
                recordings=len({r['uid'] for r in context['changes']}),transfer_allowed=len(trials)==3
                and sum(t['passed'] for t in trials)>=2 and averages['new']<averages['old'])
    print(report)
    dump(OUT/'verified.json',dict(report,files=files))


if __name__=='__main__':verify()
