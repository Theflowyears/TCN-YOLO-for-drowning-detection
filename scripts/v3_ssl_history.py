"""E23j: restore actual preceding motion at continuous window boundaries."""
from pathlib import Path
import statistics
import torch
from v3_ssl_context import BASE,OUT,read,sha,dump
from v3_ssl_disjoint import inputs,protected,subset,fit,evaluate,check_lineage


def restore(pack,changes,only_training=False):
    def key(h,t,f):return h,str(t),tuple(f)
    ids=[key(h,t,f) for h,t,f in zip(pack['sources'],pack['track_ids'],pack['frames'],strict=True)]
    if len(set(ids))!=len(ids):raise ValueError('duplicate windows')
    origins={(h,t,f[-2:]):i for i,(h,t,f) in enumerate(ids)}
    idx={v:i for i,v in enumerate(ids)}
    touched=set()
    x=pack['features'].clone()
    for row in changes:
        k=key(row['source'],row['track'],row['frames'])
        if k not in idx:continue
        i=idx[k]
        if only_training and pack['clips'][i] in pack['validation_groups']:continue
        j=origins.get(key(row['source'],row['track'],row['context']))
        if (j is None or pack['clips'][j]!=pack['clips'][i] or i in touched
                or row['context'][-1]>=row['frames'][0]):
            raise ValueError('unallocated or reused history')
        values=torch.tensor(row['values'],dtype=x.dtype)
        if values.shape!=(2,32) or not torch.isfinite(values).all():
            raise ValueError('invalid boundary')
        for a,b in ((values[0,:8],x[i,0,:8]),(values[1,:27],x[i,1,:27]),(values[1,28:],x[i,1,28:])):
            torch.testing.assert_close(a,b,rtol=0,atol=1e-6)
        if x[i,0,23]!=0 or values[0,23]!=1:raise ValueError('wrong flow state')
        x[i,:2]=values
        touched.add(i)
    return dict(pack,features=x),len(touched)


def run():
    torch.set_num_threads(2)
    context=OUT/'context.json'
    report=read(context)
    parent=read(BASE/'verified.json')
    if (report['code']!=sha(Path(__file__).with_name('v3_ssl_context.py')) or report['parent']!=sha(BASE/'verified.json')
            or parent['summary']!=sha(BASE/'summary.json') or parent['verified']!=15
            or len(report['changes'])!=report['counts']['recovered'] or not report['changes']):
        raise ValueError('changed boundary evidence')
    reserved=protected()
    data,parts,_,_,_=inputs(reserved)
    plan=dict(parent=parent['summary'],code=sha(__file__),context=sha(context),diagnostic_only=True,
              hypothesis='Retaining valid prior motion improves next-step prediction on held-out continuous tracks',
              variable='training history at 16-step boundary',metric='macro MAE on same corrected outer folds',
              screen='seed 42 lower error and at least 3 folds improved',added_frames=0,approved_frames=0,blind=0)
    p=OUT/'plan.json'
    if p.exists() and read(p)!=plan:raise ValueError('changed experiment')
    dump(p,plan)
    trials=[]
    for seed,prior in zip((42,123,2026),read(BASE/'summary.json')['trials'],strict=True):
        scores=[]
        if prior['seed']!=seed:raise ValueError('wrong control seed')
        for i,outer in enumerate(parts):
            val=parts[(i+1)%5]
            a=BASE/str(seed)/f'fold{i}.pt'
            b=a.with_suffix('.pth')
            ref=prior['folds'][i]
            if sha(a)!=ref['input_sha256'] or sha(b)!=ref['checksum']:raise ValueError('changed control files')
            original=torch.load(a,weights_only=True)
            if set(original['validation_groups'])!=val or outer&set(original['clips']):raise ValueError('fold overlap')
            train,count=restore(original,report['changes'],True)
            train['code']=dict(original['code'],context=sha(context),experiment=sha(p))
            test=subset(data,val,outer)
            check_lineage(test,{},[],reserved)
            online,n=restore(test,report['changes'])
            control=torch.load(b,weights_only=True)
            if evaluate(control,test,seed)['trained']!=ref['new']:raise ValueError('control mismatch')
            model,stats=fit(OUT/str(seed),i,seed,train,{},reserved)
            if stats['train_frames']!=ref['train_frames'] or stats['validation_frames']!=ref['validation_frames']:
                raise ValueError('changed sample counts')
            old,new=[evaluate(m,online,seed)['trained'] for m in (control,model)]
            if set(old)!=outer or set(new)!=outer:raise ValueError('missing pairs')
            scores.append(dict(**stats,old=old,new=new,unmodified_test=evaluate(model,test,seed)['trained'],
                               corrected_train=count,corrected_probe=n))
            print(seed,i,count,n,statistics.mean(old.values()),statistics.mean(new.values()),flush=True)
        means={k:statistics.mean(v for r in scores for v in r[k].values()) for k in ('old','new','unmodified_test')}
        wins=sum(statistics.mean(r['new'].values())<statistics.mean(r['old'].values()) for r in scores)
        passed=means['new']<means['old'] and wins>=3
        trials.append(dict(seed=seed,folds=scores,means=means,wins=wins,passed=passed))
        print(means,wins,flush=True)
        dump(OUT/'summary.json',dict(plan=sha(p),trials=trials,diagnostic_only=True,approved_frames=0,blind=0,
             screening_complete=seed==2026 or (seed==42 and not passed)))
        if seed==42 and not passed:break


if __name__=='__main__':run()
