"""Non-deployable supervised diagnostic on selected underwater image indices only."""
from collections import Counter
import json,statistics
import torch
from v3_underwater_motion import OUT,O,read,sha
from train_paired_motion import _train_motion_net,WaterMotionStdKinTCN


def split(rows,i):
    val=[]
    for cls in (0,2):
        ids=[j for j,r in enumerate(rows) if r['endpoint']==cls]
        if len(ids)<10:raise ValueError('too few index windows')
        val.extend(ids[len(ids)*i//5:len(ids)*(i+1)//5])
    blocked={s for j in val for f in rows[j]['frames'] if f is not None for s in range(f-32,f+33)}
    train=[j for j,r in enumerate(rows) if r['endpoint'] in (0,2) and not blocked.intersection(r['frames'])]
    if {rows[j]['endpoint'] for j in train}!={0,2}:raise ValueError('insufficient coverage')
    return train,val


def metrics(y,p):
    pos=p[y==1]
    neg=p[y==0]
    diff=pos[:,None]-neg[None,:]
    return dict(ba=float(((pos>=.5).double().mean()+(neg<.5).double().mean())/2),
                auc=float(((diff>0).double()+.5*(diff==0)).mean()),
                confusion=torch.bincount(2*y+(p>=.5).long(),minlength=4).reshape(2,2).tolist())


def run(seed):
    torch.set_num_threads(2)
    path=OUT/'index.pt'
    inv=read(OUT/'inventory.json')
    if inv['index_sha256']!=sha(path) or inv['approved_frames']!=0:raise ValueError('invalid inputs')
    data=torch.load(path,weights_only=True)
    if data['key'][2]!=sha('scripts/v3_underwater_motion.py'):raise ValueError('stale extraction')
    rows=data['windows']
    ids=[f for r in rows for f in r['frames'] if f is not None]
    if len(ids)!=len(set(ids)):raise ValueError('frame reuse')
    raw=torch.stack([r['x'] for r in rows])
    m=torch.stack([r['mask'] for r in rows])
    labels=torch.tensor([r['labels'] for r in rows])
    labels[labels==1]=-100
    labels[labels==2]=1
    y=labels[:,-1]
    pre=O/'pretraining/E23d'/str(seed)
    base=read(O.parent/'dual_v2/surface.json')
    target=OUT/str(seed)
    target.mkdir(exist_ok=False)
    conditions={}
    for mode in ('scratch','transfer','static'):
        x=raw.clone()
        if mode=='static':x[:,:,8:]=0
        predictions=[]
        trials=[]
        for i in range(5):
            tr,va=split(rows,i)
            enc=None
            initial=None
            if mode=='transfer':
                file=pre/f'fold{i}.pth'
                initial=sha(file)
                if initial!=read(pre/'report.json')['folds'][i]['checksum']:raise ValueError('changed initialization')
                enc=torch.load(file,map_location='cpu',weights_only=True)
                if not all(g.startswith('dvids:') for g in enc['source_groups']):raise ValueError('unexpected pretraining')
            net,losses,_=_train_motion_net(x[tr],m[tr],labels[tr],y[tr],torch.full((len(tr),),16),
                ['UDDD']*len(tr),enc,model_type=WaterMotionStdKinTCN,epochs=base['epochs'],
                lr=base['learning_rate'],label_smoothing=base['label_smoothing'],seed=seed,device='cpu',
                weight_decay=base['weight_decay'],dropout=base['dropout'],pos_weight=base['pos_weight'],
                hidden_dim=24,layers=2,no_perturb=True,endpoint=True)
            for head in (net.head,net.frame_head):
                if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in head.parameters()):
                    raise ValueError('missing head gradient')
            net.eval()
            with torch.no_grad():
                w,f=net(x[va],m[va])
                prob=w.softmax(-1)[:,1]
                local=f[:,-1].softmax(-1)[:,1]
            if not torch.isfinite(prob+local).all():raise ValueError('invalid prediction')
            model=target/f'{mode}_{i}.pt'
            # Intentionally not in the operational checkpoint format.
            torch.save(dict(index_probe_only=True,diagnostic_only=True,parameters=net.state_dict(),
                            train=tr,validation=va,initial=initial,source=inv['index_sha256']),model)
            predictions.extend(zip(va,prob.tolist(),local.tolist()))
            trials.append(dict(fold=i,train=len(tr),validation=len(va),loss=losses[-1],both_gradients=True,
                               sha256=sha(model),initial=initial,**metrics(y[va],prob)))
        predictions.sort()
        if [p[0] for p in predictions]!=[j for j,t in enumerate(y.tolist()) if t>=0]:raise ValueError('coverage')
        actual=y[[p[0] for p in predictions]]
        window=metrics(actual,torch.tensor([p[1] for p in predictions]))
        steps=metrics(actual,torch.tensor([p[2] for p in predictions]))
        print(seed,mode,window,steps,flush=True)
        conditions[mode]=dict(window=window,endpoint=steps,folds=trials,predictions=predictions)
    result=dict(diagnostic_only=True,seed=seed,source_groups=1,approved_frames=0,blind=0,code=sha(__file__),
                training_code=sha('scripts/train_paired_motion.py'),index_sha256=inv['index_sha256'],
                limitation='Underwater image order only, unknown timestamps, actor and session. Not independent.',
                conditions=conditions)
    (target/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=42,choices=(42,123,2026))
    run(p.parse_args().seed)
