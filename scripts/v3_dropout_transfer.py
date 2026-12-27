"""Diagnostic only. Transfer detection gap patterns, never labels, between training archives."""
import random
import time
import cv2
import torch
import v3_underwater_motion as source
from v3_underwater_probe import OUT,O,read,sha,split,metrics,_train_motion_net,WaterMotionStdKinTCN
from v3_mob_shift import checked_windows
from v3_sources import dump

DEST=OUT/'gap_transfer'
CONFIG=O.parent/'dual_v2/surface.json'


def templates(windows):
    pools=[set(),set()]
    for w in windows:
        if w['K5']['reason']!='paired':
            continue
        pattern=tuple(w['K5']['mask'].tolist())
        if not all(pattern):
            pools[int(w['clip'].split('_')[2])%2].add(pattern)
    train,probe=pools
    result=[sorted(train-probe),sorted(probe-train)]
    if not all(result):
        raise ValueError('need disjoint detection patterns')
    return result


def corrupt(seq,pool,rng):
    valid=[r is not None for r in seq]
    for pat in rng.sample(pool,len(pool)):
        kept=[i for i in range(len(seq)) if valid[i] and pat[i]]
        if (len(kept)>=3 and kept[-1]==15 and len(kept)<sum(valid) and
                all(b-a<=4 for a,b in zip(kept,kept[1:]))):
            return [r if ok else None for r,ok in zip(seq,pat,strict=True)]
    raise ValueError('no compatible detection pattern')


def features(seq):
    return source.features([(r['frame']/30,r['box'],r['patch']) if r else None for r in seq])


def build():
    path=OUT/'index.pt'
    if sha(path)!=read(OUT/'inventory.json')['index_sha256']:
        raise ValueError('changed index')
    frozen=torch.load(path,weights_only=True)
    info=read(source.D/'source.json')
    archive=source.D/info['file']
    ref=O/'semantic/underwater/features.pt'
    key=[sha(p) for p in [archive,ref,source.__file__,'scripts/v3_pair.py',
         'src/drone_rescue/temporal/motion.py','src/drone_rescue/temporal/kinematics.py']]
    if key[:3]!=frozen['key'][:3] or info['license']!='cc-by-4.0':
        raise ValueError('stale extraction')
    rows=frozen['windows']
    registry={r['frame']:(r['sha256'],r['label']) for r in torch.load(ref,weights_only=True)['rows']}
    pools=templates(checked_windows())
    rng=random.Random(42)
    arrays=[[],[],[]]
    drift=0.
    for seq,r in zip(source.windows(source.samples(archive,registry)),rows,strict=True):
        if ([x['frame'] if x else None for x in seq]!=r['frames'] or
                [x['label'] if x else -100 for x in seq]!=r['labels']):
            raise ValueError('frame mismatch')
        original=features(seq)
        if not torch.equal(original[1],r['mask']):
            raise ValueError('different slot mask')
        drift=max(drift,float((original[0]-r.pop('x')).abs().max()))
        arrays[0].append(original)
        for arm,pool in zip(arrays[1:],pools,strict=True):
            arm.append(features(corrupt(seq,pool,rng)))
    print('distinct gap templates',list(map(len,pools)),flush=True)
    print('max historical feature change',drift,flush=True)
    return rows,[tuple(map(torch.stack,zip(*a))) for a in arrays],pools,drift


def evaluate(net,data,va):
    x,m=data
    with torch.no_grad():
        w,f=net.eval()(x[va],m[va])
        return torch.stack((w,f[:,-1]),1).softmax(-1)[:,:,1]


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    DEST.mkdir(parents=True,exist_ok=True)
    key={p:sha(p) for p in (__file__,'scripts/train_paired_motion.py','scripts/v3_underwater_probe.py',
         'src/drone_rescue/temporal/tcn.py','scripts/v3_mob_shift.py','scripts/v3_pair.py',
         'src/drone_rescue/temporal/motion.py','src/drone_rescue/temporal/kinematics.py',source.__file__)}
    key.update(index=sha(OUT/'index.pt'),mob=sha(O/'paired/mob_person/report.json'),config=sha(CONFIG))
    cache=DEST/'inputs.pt'
    if not cache.exists():
        rows,data,pools,drift=build()
        torch.save(dict(key=key,rows=rows,data=data,pools=pools,drift=drift),cache.with_suffix('.tmp'))
        cache.with_suffix('.tmp').rename(cache)
    saved=torch.load(cache,weights_only=True)
    if saved['key']!=key:
        raise ValueError('changed experiment')
    rows=saved['rows']
    original,perturbed,probe=saved['data']
    labels=torch.tensor([r['labels'] for r in rows])
    labels[labels==1]=-100
    labels[labels==2]=1
    y=labels[:,-1]
    cfg=read(CONFIG)
    trials=[]
    for seed in (42,123,2026):
        parent=read(OUT/str(seed)/'report.json')
        if parent['index_sha256']!=key['index'] or parent['training_code']!=key['scripts/train_paired_motion.py']:
            raise ValueError('stale parent')
        baseline=parent['conditions']['scratch']
        results={k:[] for k in ('original_clean','original_gaps','augmented_clean','augmented_gaps')}
        ids=[]
        folds=[]
        for i in range(5):
            tr,va=split(rows,i)
            ids.extend(va)
            ref=OUT/str(seed)/f'scratch_{i}.pt'
            parent_model=torch.load(ref,weights_only=True)
            if (sha(ref)!=baseline['folds'][i]['sha256'] or tr!=parent_model['train'] or va!=parent_model['validation']):
                raise ValueError('changed folds')
            for mode in ('original','augmented'):
                selected=random.Random(42+i).sample(tr,round(len(tr)*.2)) if mode=='augmented' else []
                x,m=[a.clone() for a in original]
                x[selected],m[selected]=perturbed[0][selected],perturbed[1][selected]
                target=labels.masked_fill(~m,-100)
                dest=DEST/f'{mode}_{seed}_{i}.pt'
                identity=dict(seed=seed,fold=i,parent=sha(ref),selected=selected,cache=sha(cache),diagnostic_only=True)
                if not dest.exists():
                    start=time.monotonic()
                    net,losses,_=_train_motion_net(x[tr],m[tr],target[tr],y[tr],torch.full((len(tr),),16),
                        ['UDDD']*len(tr),None,model_type=WaterMotionStdKinTCN,epochs=cfg['epochs'],
                        lr=cfg['learning_rate'],label_smoothing=cfg['label_smoothing'],seed=seed,device='cpu',
                        weight_decay=cfg['weight_decay'],dropout=cfg['dropout'],pos_weight=cfg['pos_weight'],
                        hidden_dim=24,layers=2,no_perturb=True,endpoint=True)
                    for head in (net.head,net.frame_head):
                        if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in head.parameters()):
                            raise ValueError('missing gradient')
                    torch.save(dict(identity=identity,parameters=net.state_dict(),loss=losses[-1],
                                    seconds=time.monotonic()-start),dest.with_suffix('.tmp'))
                    dest.with_suffix('.tmp').rename(dest)
                model=torch.load(dest,weights_only=True)
                if model['identity']!=identity:
                    raise ValueError('stale model')
                net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2))
                net.load_state_dict(model['parameters'])
                results[mode+'_clean'].append(evaluate(net,original,va))
                results[mode+'_gaps'].append(evaluate(net,probe,va))
                folds.append(dict(mode=mode,fold=i,sha256=sha(dest),seconds=model['seconds'],replaced=len(selected)))
                print(seed,i,len(tr),len(va),flush=True)
        pred={k:torch.cat(v) for k,v in results.items()}
        if not all(torch.isfinite(v).all() for v in pred.values()):
            raise ValueError('invalid predictions')
        expected=torch.tensor([r[1:] for r in baseline['predictions']])
        if sorted(ids)!=[r[0] for r in baseline['predictions']]:
            raise ValueError('wrong validation slots')
        if saved['drift']==0:torch.testing.assert_close(pred['original_clean'][torch.tensor(ids).argsort()],expected,atol=1e-5,rtol=0)
        scores={k:{name:metrics(y[ids],v[:,j]) for j,name in enumerate(('window','last'))} for k,v in pred.items()}
        trials.append(dict(seed=seed,folds=folds,scores=scores))
        print({k:round(v['window']['ba'],4) for k,v in scores.items()},flush=True)
        dump(DEST/'report.json',dict(diagnostic_only=True,approved_frames=0,blind=0,code=key,cache=sha(cache),
             feature_drift=saved['drift'],windows=len(ids),templates=list(map(len,saved['pools'])),trials=trials,
             limitation='UDDD train indices only. Unknown capture clock and identities. Simulated holes from MOBDrone. No formal performance claim.'))


if __name__=='__main__':
    run()
