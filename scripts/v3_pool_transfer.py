"""Paired E23h vs E23i initialization on the same labelled underwater diagnostic."""
import statistics
import time
import torch
from v3_disjoint_transfer import (CONTROL,CONFIG,read,sha,evaluate,metrics,split,WaterMotionStdKinTCN,
    _train_motion_net,dump,DEST as BASE)
from v3_ssl_pool import OUT as PRE
from run_v3 import pool_files,O

OUT=BASE.parent/'pool_transfer'


def run():
    torch.set_num_threads(2)
    verified=read(PRE/'verified.json')
    if not verified['accepted_for_transfer'] or verified['verified']!=15 or not list(pool_files(O)):
        raise ValueError('pool screening failed')
    parent=read(BASE/'report.json')
    cache=CONTROL/'inputs.pt'
    if (parent['control']!=sha(CONTROL/'verified.json') or
        read(CONTROL/'verified.json')['report']!=sha(CONTROL/'report.json') or
        read(CONTROL/'report.json')['cache']!=sha(cache)):
        raise ValueError('unverified labels')
    saved=torch.load(cache,weights_only=True)
    if saved['key']['config']!=sha(CONFIG) or saved['key']['scripts/train_paired_motion.py']!=sha('scripts/train_paired_motion.py'):
        raise ValueError('changed training settings')
    cfg=read(CONFIG)
    original,_,probe=saved['data']
    x,m=original
    rows=saved['rows']
    target=torch.tensor([r['labels'] for r in rows])
    target[target==1]=-100
    target[target==2]=1
    y=target[:,-1]
    target=target.masked_fill(~m,-100)
    OUT.mkdir(exist_ok=True)
    trials=[]
    for seed,old in zip((42,123,2026),parent['trials'],strict=True):
        if seed!=old['seed']:raise ValueError('changed seed')
        scores={k:[] for k in ('old','old_gap','new','new_gap')}
        ids=[]
        files={}
        for i in range(5):
            tr,va=split(rows,i)
            ids.extend(va)
            ref=BASE/f'transfer_{seed}_{i}.pt'
            dest=OUT/ref.name
            init=PRE/str(seed)/f'fold{i}.pth'
            if sha(ref)!=old['files'][ref.name] or sha(init)!=verified['files'][f'{seed}/fold{i}.pth']:
                raise ValueError('changed checkpoint')
            key=dict(encoder=sha(init),control=sha(ref),code=sha(__file__),cache=sha(cache),seed=seed,fold=i)
            if not dest.exists():
                start=time.monotonic()
                model,losses,_=_train_motion_net(x[tr],m[tr],target[tr],y[tr],torch.full((len(tr),),16),
                    ['UDDD']*len(tr),torch.load(init,weights_only=True),model_type=WaterMotionStdKinTCN,
                    epochs=cfg['epochs'],lr=cfg['learning_rate'],label_smoothing=cfg['label_smoothing'],
                    seed=seed,device='cpu',weight_decay=cfg['weight_decay'],dropout=cfg['dropout'],
                    pos_weight=cfg['pos_weight'],hidden_dim=24,layers=2,no_perturb=True,endpoint=True)
                for head in (model.head,model.frame_head):
                    if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
                               for p in head.parameters()):
                        raise ValueError('missing head gradient')
                torch.save(dict(identity=key,parameters=model.state_dict(),both_gradients=True,
                    diagnostic_only=True,seconds=time.monotonic()-start,loss=losses[-1]),dest.with_suffix('.tmp'))
                dest.with_suffix('.tmp').rename(dest)
            for name,path in [('old',ref),('new',dest)]:
                saved_model=torch.load(path,weights_only=True)
                if not saved_model['both_gradients'] or (name=='new' and saved_model['identity']!=key):
                    raise ValueError('invalid model')
                net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2))
                net.load_state_dict(saved_model['parameters'])
                scores[name].append(evaluate(net,original,va))
                scores[name+'_gap'].append(evaluate(net,probe,va))
            files[dest.name]=sha(dest)
            print(seed,i,flush=True)
        if sorted(ids)!=[i for i,v in enumerate(y.tolist()) if v>=0]:raise ValueError('incomplete predictions')
        for name,tensors in scores.items():
            pred=torch.cat(tensors)
            if not torch.isfinite(pred).all():raise ValueError('invalid predictions')
            scores[name]={k:metrics(y[ids],pred[:,j]) for j,k in enumerate(('window','last'))}
            if name.startswith('old') and scores[name]!=old['scores'][name.replace('old','transfer')]:
                raise ValueError('control replay mismatch')
        trials.append(dict(seed=seed,files=files,scores=scores))
    means={name:{k:statistics.mean(t['scores'][name][k]['ba'] for t in trials) for k in ('window','last')} for name in scores}
    dump(OUT/'report.json',dict(diagnostic_only=True,approved_frames=0,blind=0,trials=trials,means=means,
          code=sha(__file__),parent=sha(PRE/'verified.json'),control=sha(BASE/'report.json'),
          variable='E23i vs E23h initialization',hypothesis='Extra pool motions improve underwater classification',
          limitation='Single underwater source, no independent recording/session split. Synthetic gaps only.'))
    print(means)


if __name__=='__main__':run()
