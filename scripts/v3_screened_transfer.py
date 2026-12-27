"""Verify both screened SSL arms and compare transfer to the fixed UDDD diagnostic."""
from collections import defaultdict
import statistics
import time
import torch
from v3_ssl_screened import P, REPORT, intake, verify, protected, check_lineage, screened_subset, augment, probe
from v3_underwater_probe import OUT, read, sha, split, metrics, _train_motion_net, WaterMotionStdKinTCN
from v3_sources import dump

DEST=OUT/'screened'
SUMMARY=P/'E23g/summary.json'
ARMS=('E23f','E23g')


def compare(pack,expected):
    if not torch.equal(pack['features'],expected['features']):
        raise ValueError('changed SSL inputs')
    for key in ('frames','clips','track_ids','sources','validation_groups','source_groups'):
        if pack[key]!=expected[key]:raise ValueError('changed SSL split '+key)


def verify_arms():
    meta=read(SUMMARY)
    if meta['overlap']!=sha(REPORT) or any(sha(p)!=h for p,h in meta['code'].items()):
        raise ValueError('changed input or training code')
    if [t['seed'] for t in meta['trials']]!=[42,123,2026]:
        raise ValueError('incomplete screening')
    reserved=protected()
    allowed,windows,evidence=intake()
    if meta['intake']!=evidence:raise ValueError('screen changed')
    pairs=defaultdict(list)
    checkpoints={}
    for trial in meta['trials']:
        seed=trial['seed']
        for i,fold in enumerate(trial['folds']):
            old,_=verify(seed,i,{},[],reserved)
            base=screened_subset(torch.load(old.with_suffix('.pt'),weights_only=True),allowed)
            expanded=augment(base,windows)
            errors=[]
            for arm,expected in zip(ARMS,(base,expanded),strict=True):
                info=fold[arm]
                model=P/arm/str(seed)/f'fold{i}.pth'
                path=model.with_suffix('.pt')
                if info['fold']!=i or sha(path)!=info['input_sha256'] or sha(model)!=info['checksum']:
                    raise ValueError('checkpoint or input mismatch')
                data=torch.load(path,weights_only=True)
                compare(data,expected)
                enc=torch.load(model,weights_only=True)
                groups,_=check_lineage(data,{},[],reserved)
                if (enc['data_sha256']!=info['input_sha256'] or groups!=enc['train_groups']
                    or enc['validation_groups']!=base['validation_groups'] or not enc['diagnostic_only']):
                    raise ValueError('SSL lineage mismatch')
                net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2))
                net.fit_feature_norm(data['features'][[g in groups for g in data['clips']]])
                for key in ('feat_mean','feat_std'):
                    torch.testing.assert_close(getattr(net,key),enc['train_only_norm'][key])
                error=probe(enc,base)
                if abs(float(error.mean())-info['mae'])>1e-6:raise ValueError('probe drift')
                errors.append(error.tolist())
                checkpoints[seed,i,arm]=enc,info['checksum']
            held=[g for g in base['clips'] if g in base['validation_groups']]
            for g,a,b in zip(held,*errors,strict=True):pairs[g].append(b-a)
    if len(checkpoints)!=30:raise ValueError('missing checkpoint')
    delta={g:statistics.mean(v) for g,v in pairs.items()}
    dump(P/'E23g/audit.json',dict(diagnostic_only=True,verified=len(checkpoints),source=sha(SUMMARY),
         improved=sum(d<0 for d in delta.values()),groups=len(delta),mae_difference=delta))
    print('verified',len(checkpoints),'source deltas',delta,flush=True)
    return checkpoints


def run():
    torch.set_num_threads(2)
    checkpoints=verify_arms()
    DEST.mkdir(exist_ok=True)
    path=OUT/'index.pt'
    inv=read(OUT/'inventory.json')
    if inv['index_sha256']!=sha(path) or inv['approved_frames']!=0:raise ValueError('changed inputs')
    dataset=torch.load(path,weights_only=True)
    if dataset['key'][2]!=sha('scripts/v3_underwater_motion.py'):raise ValueError('stale extraction')
    rows=dataset['windows']
    x=torch.stack([r['x'] for r in rows])
    m=torch.stack([r['mask'] for r in rows])
    labels=torch.tensor([r['labels'] for r in rows])
    labels[labels==1]=-100
    labels[labels==2]=1
    y=labels[:,-1]
    config=P.parents[1]/'dual_v2/surface.json'
    cfg=read(config)
    code={p:sha(p) for p in (__file__,'scripts/v3_underwater_probe.py','scripts/train_paired_motion.py')}
    results=[]
    for seed in (42,123,2026):
        reference=read(OUT/str(seed)/'report.json')
        if reference['index_sha256']!=inv['index_sha256'] or reference['training_code']!=code['scripts/train_paired_motion.py']:
            raise ValueError('changed original probe')
        for arm in ARMS:
            pred=[]
            folds=[]
            for i in range(5):
                tr,va=split(rows,i)
                enc,h=checkpoints[seed,i,arm]
                key=dict(seed=seed,train=tr,validation=va,initial=h,index=sha(path),code=code,config=sha(config))
                model=DEST/f'{seed}_{arm}_{i}.pt'
                if not model.exists():
                    start=time.monotonic()
                    net,losses,_=_train_motion_net(x[tr],m[tr],labels[tr],y[tr],torch.full((len(tr),),16),
                        ['UDDD']*len(tr),enc,model_type=WaterMotionStdKinTCN,epochs=cfg['epochs'],
                        lr=cfg['learning_rate'],label_smoothing=cfg['label_smoothing'],seed=seed,device='cpu',
                        weight_decay=cfg['weight_decay'],dropout=cfg['dropout'],pos_weight=cfg['pos_weight'],
                        hidden_dim=24,layers=2,no_perturb=True,endpoint=True)
                    for head in (net.head,net.frame_head):
                        if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in head.parameters()):
                            raise ValueError('missing gradient')
                    torch.save(dict(key=key,diagnostic_only=True,parameters=net.state_dict(),
                                    seconds=time.monotonic()-start,loss=losses[-1]),model.with_suffix('.tmp'))
                    model.with_suffix('.tmp').rename(model)
                saved=torch.load(model,weights_only=True)
                if saved['key']!=key:raise ValueError('stale transfer')
                net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2)).eval()
                net.load_state_dict(saved['parameters'])
                with torch.no_grad():
                    w,f=net(x[va],m[va])
                    prob=w.softmax(-1)[:,1]
                    local=f[:,-1].softmax(-1)[:,1]
                    if not torch.isfinite(prob+local).all():raise ValueError('invalid risk')
                pred.extend(zip(va,prob.tolist(),local.tolist()))
                folds.append(dict(fold=i,checksum=sha(model),initial=h,seconds=saved['seconds'],loss=saved['loss'],
                                  **metrics(y[va],prob)))
            pred.sort()
            ids=[r[0] for r in pred]
            if ids!=[r[0] for r in reference['conditions']['scratch']['predictions']]:
                raise ValueError('inconsistent validation')
            score=metrics(y[ids],torch.tensor([r[1] for r in pred]))
            frame=metrics(y[ids],torch.tensor([r[2] for r in pred]))
            print(seed,arm,score,flush=True)
            results.append(dict(seed=seed,arm=arm,window=score,endpoint=frame,predictions=pred,folds=folds))
    means={arm:{head:{key:statistics.mean(t[head][key] for t in results if t['arm']==arm)
                      for key in ('ba','auc')} for head in ('window','endpoint')} for arm in ARMS}
    dump(DEST/'report.json',dict(diagnostic_only=True,source_groups=1,approved_frames=0,blind=0,
         limitation='Underwater still-image order only. Unknown original frame times, persons and recording sessions.',
         parent=sha(SUMMARY),code=code,means=means,trials=results))
    print(means)


if __name__=='__main__':run()
