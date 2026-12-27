"""E24-size. Same supervised UDDD index folds, replace just absolute crop size."""
import statistics,time
import torch
from v3_dropout_transfer import (DEST as CONTROL,CONFIG,read,sha,evaluate,metrics,split,
    WaterMotionStdKinTCN,_train_motion_net,dump)
from v3_location_probe import OUT as PROBE,scale_pixels

OUT=CONTROL.parent/'size_ablation'


def without_size(data):
    x,m=data
    z=x.clone()
    z[:,:,1]=0
    return z,m


def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    ref=read(CONTROL/'verified.json')
    parent=read(CONTROL/'report.json')
    cache=CONTROL/'inputs.pt'
    probe=PROBE/'pixel_size.json'
    if (ref['report']!=sha(CONTROL/'report.json') or parent['cache']!=sha(cache)
        or read(probe)['code']!=sha('scripts/v3_location_probe.py')):
        raise ValueError('changed parent')
    saved=torch.load(cache,weights_only=True)
    if saved['key']['config']!=sha(CONFIG) or saved['key']['scripts/train_paired_motion.py']!=sha('scripts/train_paired_motion.py'):
        raise ValueError('changed training recipe')
    plan=dict(diagnostic_only=True,approved_frames=0,blind=0,code=sha(__file__),cache=sha(cache),
              control=sha(CONTROL/'verified.json'),probe=sha(probe),variable='zero input column 1 in train and test',
              hypothesis='Removing absolute pixel size reduces input-scale sensitivity without losing behavior accuracy',
              gate='seed 42, no BA drop over 1pp on either head clean or gaps, lower mean scale sensitivity',
              limitation='Single underwater source. Simulated gaps. No evidence of aerial event performance.')
    path=OUT/'plan.json'
    if path.exists() and read(path)!=plan:raise ValueError('different experiment')
    dump(path,plan)
    cfg=read(CONFIG)
    original,_,gaps=saved['data']
    x,m=without_size(original)
    rows=saved['rows']
    target=torch.tensor([r['labels'] for r in rows])
    target[target==1]=-100
    target[target==2]=1
    y=target[:,-1]
    target=target.masked_fill(~m,-100)
    conditions=dict(clean=original,gaps=gaps,half=(scale_pixels(*original,.5),m))
    trials=[]
    for seed,control in zip((42,123,2026),parent['trials'],strict=True):
        if control['seed']!=seed:raise ValueError('wrong seed')
        preds={k:[] for k in ('original_clean','original_gaps','original_half','removed_clean','removed_gaps','removed_half')}
        ids=[]
        files={}
        for i in range(5):
            tr,va=split(rows,i)
            ids.extend(va)
            base=CONTROL/f'original_{seed}_{i}.pt'
            if sha(base)!=ref['files'][base.name]:raise ValueError('changed baseline')
            dest=OUT/f'removed_{seed}_{i}.pt'
            key=dict(plan=sha(path),seed=seed,fold=i,train=tr,validation=va,control=sha(base))
            if not dest.exists():
                start=time.monotonic()
                net,losses,_=_train_motion_net(x[tr],m[tr],target[tr],y[tr],torch.full((len(tr),),16),
                    ['UDDD']*len(tr),None,model_type=WaterMotionStdKinTCN,epochs=cfg['epochs'],
                    lr=cfg['learning_rate'],label_smoothing=cfg['label_smoothing'],seed=seed,device='cpu',
                    weight_decay=cfg['weight_decay'],dropout=cfg['dropout'],pos_weight=cfg['pos_weight'],
                    hidden_dim=24,layers=2,no_perturb=True,endpoint=True)
                for head in (net.head,net.frame_head):
                    if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
                               for p in head.parameters()):raise ValueError('missing head gradient')
                torch.save(dict(identity=key,parameters=net.state_dict(),diagnostic_only=True,loss=losses[-1],
                                both_gradients=True,seconds=time.monotonic()-start),dest.with_suffix('.tmp'))
                dest.with_suffix('.tmp').rename(dest)
            for name,p in [('original',base),('removed',dest)]:
                model=torch.load(p,weights_only=True)
                if name=='removed' and (model['identity']!=key or not model['both_gradients']):
                    raise ValueError('invalid candidate')
                net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2))
                net.load_state_dict(model['parameters'])
                for c,values in conditions.items():
                    data=without_size(values) if name=='removed' else values
                    preds[name+'_'+c].append(evaluate(net,data,va))
            files[dest.name]=sha(dest)
            print(seed,i,flush=True)
        if sorted(ids)!=[i for i,v in enumerate(y.tolist()) if v>=0]:raise ValueError('incomplete holdout')
        preds={k:torch.cat(v) for k,v in preds.items()}
        if not all(torch.isfinite(p).all() for p in preds.values()):raise ValueError('invalid predictions')
        scores={k:{n:metrics(y[ids],v[:,j]) for j,n in enumerate(('window','last'))} for k,v in preds.items()}
        for name in ('original_clean','original_gaps'):
            if scores[name]!=control['scores'][name]:raise ValueError('control replay failed')
        delta={c:{k:scores['removed_'+c][k]['ba']-scores['original_'+c][k]['ba'] for k in ('window','last')}
               for c in conditions}
        sensitivity={k:float((preds[k+'_clean']-preds[k+'_half']).abs().mean()) for k in ('original','removed')}
        passed=(sensitivity['removed']<sensitivity['original'] and
                min(v for c in ('clean','gaps') for v in delta[c].values())>=-.01)
        trials.append(dict(seed=seed,files=files,scores=scores,delta=delta,sensitivity=sensitivity,passed=passed))
        print(delta,sensitivity,passed,flush=True)
        dump(OUT/'report.json',dict(diagnostic_only=True,approved_frames=0,blind=0,selected=False,plan=sha(path),
             trials=trials,complete=seed==2026 or (seed==42 and not passed),windows=len(ids)))
        if seed==42 and not passed:break


if __name__=='__main__':run()
