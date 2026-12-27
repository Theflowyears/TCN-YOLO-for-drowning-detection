"""E23h encoder transfer. Frozen UDDD diagnostic only, never a deployable model."""
import statistics,time
import torch
from v3_dropout_transfer import DEST as CONTROL,CONFIG,read,sha,evaluate,metrics,split,WaterMotionStdKinTCN,_train_motion_net,dump
from v3_ssl_disjoint import DEST as PRE

DEST=CONTROL.parent/'disjoint_transfer'


def run():
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    verified=read(PRE/'verified.json')
    previous=read(CONTROL/'verified.json')
    cache=CONTROL/'inputs.pt'
    if (verified['report']!=sha(PRE/'summary.json') or verified['verified']!=15 or
        previous['report']!=sha(CONTROL/'report.json') or read(CONTROL/'report.json')['cache']!=sha(cache)):
        raise ValueError('unverified comparison')
    saved=torch.load(cache,weights_only=True)
    if saved['key']['config']!=sha(CONFIG) or saved['key']['scripts/train_paired_motion.py']!=sha('scripts/train_paired_motion.py'):
        raise ValueError('control changed')
    cfg=read(CONFIG)
    rows=saved['rows']
    original,_,probe=saved['data']
    x,m=original
    labels=torch.tensor([r['labels'] for r in rows])
    labels[labels==1]=-100
    labels[labels==2]=1
    y=labels[:,-1]
    target=labels.masked_fill(~m,-100)
    trials=[]
    for seed in (42,123,2026):
        predictions={k:[] for k in ('control','control_gap','transfer','transfer_gap')}
        ids=[]
        files={}
        for i in range(5):
            tr,va=split(rows,i)
            ids.extend(va)
            ref=CONTROL/f'original_{seed}_{i}.pt'
            init=PRE/str(seed)/f'fold{i}.pth'
            if sha(ref)!=previous['files'][ref.name] or sha(init)!=verified['files'][f'{seed}/fold{i}.pth']:
                raise ValueError('model mismatch')
            enc=torch.load(init,weights_only=True)
            dest=DEST/f'transfer_{seed}_{i}.pt'
            key=dict(initial=sha(init),control=sha(ref),code=sha(__file__),seed=seed,fold=i,diagnostic_only=True)
            # The original run completed seed 42 before the coverage check rejected ignored endpoints.
            if seed==42 and dest.exists() and (DEST/'first_run.json').exists():
                old=read(DEST/'first_run.json')
                if old['code']=='4b6b3b83c0b4dfda521879acfec944ff7c3c819bd1995184eefea9bb030c1ebe' and old['files'].get(dest.name)==sha(dest):
                    key['code']=old['code']
            if not dest.exists():
                start=time.monotonic()
                net,losses,_=_train_motion_net(x[tr],m[tr],target[tr],y[tr],torch.full((len(tr),),16),
                    ['UDDD']*len(tr),enc,model_type=WaterMotionStdKinTCN,epochs=cfg['epochs'],
                    lr=cfg['learning_rate'],label_smoothing=cfg['label_smoothing'],seed=seed,device='cpu',
                    weight_decay=cfg['weight_decay'],dropout=cfg['dropout'],pos_weight=cfg['pos_weight'],
                    hidden_dim=24,layers=2,no_perturb=True,endpoint=True)
                for head in (net.head,net.frame_head):
                    if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in head.parameters()):
                        raise ValueError('missing head gradient')
                torch.save(dict(identity=key,parameters=net.state_dict(),both_gradients=True,loss=losses[-1],
                                seconds=time.monotonic()-start),dest.with_suffix('.tmp'))
                dest.with_suffix('.tmp').rename(dest)
            for name,path in [('control',ref),('transfer',dest)]:
                saved_model=torch.load(path,weights_only=True)
                if name=='transfer' and saved_model['identity']!=key:raise ValueError('stale transfer')
                net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2))
                net.load_state_dict(saved_model['parameters'])
                predictions[name].append(evaluate(net,original,va))
                predictions[name+'_gap'].append(evaluate(net,probe,va))
            files[dest.name]=sha(dest)
            print(seed,i,flush=True)
        if sorted(ids)!=[j for j,v in enumerate(y.tolist()) if v>=0]:raise ValueError('coverage')
        scores={}
        for name,values in predictions.items():
            pred=torch.cat(values)
            if not torch.isfinite(pred).all():raise ValueError('bad scores')
            scores[name]={k:metrics(y[ids],pred[:,j]) for j,k in enumerate(('window','last'))}
        trials.append(dict(seed=seed,scores=scores,files=files))
        print({k:v['window']['ba'] for k,v in scores.items()},flush=True)
    means={name:{k:statistics.mean(t['scores'][name][k]['ba'] for t in trials) for k in ('window','last')} for name in scores}
    dump(DEST/'report.json',dict(diagnostic_only=True,approved_frames=0,blind=0,trials=trials,means=means,
         code=sha(__file__),parent=sha(PRE/'verified.json'),control=sha(CONTROL/'verified.json'),
         hypothesis='Disjoint masked pretraining improves UDDD classification',variable='encoder initialization',
         limitation='Single underwater source. Unknown session and time. Synthetic gaps. No deployment claims.'))
    print(means)


if __name__=='__main__':
    run()
