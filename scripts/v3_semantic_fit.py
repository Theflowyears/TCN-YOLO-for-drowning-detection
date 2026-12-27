"""Matched diagnostic, frozen 70/30 policy, no threshold search or event claims."""
import time
import torch
from v3_semantic_index import CACHE, OUT, INDEX, identity
from v3_dropout_transfer import DEST, read, sha, dump, evaluate, metrics, split, WaterMotionStdKinTCN
from train_video_clip_head import fit_paired_linear
from drone_rescue.inference.dual import fuse


def align(cache, rows):
    ids=[i for i,r in enumerate(rows) if r['endpoint'] in (0,2)]
    if (cache['ids']!=ids or cache['x'].shape!=(len(ids),2,2048)
        or not torch.isfinite(cache['x']).all()
        or not torch.equal(cache['masks'],torch.stack([rows[i]['mask'] for i in ids]))):
        raise ValueError('misaligned video features')
    return {i:j for j,i in enumerate(ids)}


def paired(y,a,b):
    if a.shape!=b.shape or a.shape!=y.shape or not torch.isfinite(torch.stack((a,b))).all():
        raise ValueError('unpaired risk')
    p=torch.tensor([fuse(float(x),float(z),.7) for x,z in zip(a,b,strict=True)])
    correct=(a>=.5)==y.bool()
    joint=(p>=.5)==y.bool()
    return dict(**metrics(y,p),corrected=int((~correct & joint).sum()),lost=int((correct & ~joint).sum()))


def run():
    torch.set_num_threads(2)
    key,rows,_,_=identity()
    data=torch.load(CACHE,weights_only=True)
    if data['key']!=key:
        raise ValueError('changed video inputs')
    ix=align(data,rows)
    motion=DEST/'inputs.pt'
    ref=read(DEST/'verified.json')
    if ref['report']!=sha(DEST/'report.json') or sha(motion)!=read(DEST/'report.json')['cache']:
        raise ValueError('unverified motion')
    controls=torch.load(motion,weights_only=True)
    if controls['key']['index']!=sha(INDEX):
        raise ValueError('different index')
    plan=dict(diagnostic_only=True,approved_frames=0,blind=0,cache=sha(CACHE),code=sha(__file__),
              control=sha(DEST/'verified.json'),linear=sha('scripts/train_video_clip_head.py'),
              fusion=sha('src/drone_rescue/inference/dual.py'),split=sha('scripts/v3_underwater_probe.py'),
              hypothesis='Ordered RGB improves over a masked repeated endpoint and adds signal to TCN',
              variable='RGB history vs repeated endpoint; matched masks and identical folds',
              gate='Video BA and AUC exceed static, joint BA and AUC exceed motion on all three seeds',
              limits='Single underwater archive, unverified index time, publisher boxes, no detector or event proof')
    path=OUT/'plan.json'
    if path.exists() and read(path)!=plan:
        raise ValueError('different experiment')
    dump(path,plan)
    y=torch.tensor([r['endpoint']//2 for r in rows])
    files={}
    order=[]
    videos=[[],[]]
    scores={s:[] for s in (42,123,2026)}
    for i in range(5):
        tr,va=split(rows,i)
        order.extend(va)
        for j,name in enumerate(('sequence','static')):
            x=data['x'][:,j]
            target=OUT/f'{name}_{i}.pt'
            recipe=dict(plan=sha(path),train=tr,validation=va,arm=name,diagnostic_only=True,seed=42)
            if not target.exists():
                t=time.monotonic()
                head=fit_paired_linear(x[[ix[k] for k in tr]].numpy(),y[tr].numpy(),['UDDD']*len(tr),device='cpu')
                if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()):
                    raise ValueError('invalid gradient')
                torch.save(dict(recipe=recipe,weights=head.state_dict(),elapsed=time.monotonic()-t),target.with_suffix('.tmp'))
                target.with_suffix('.tmp').rename(target)
            blob=torch.load(target,weights_only=True)
            files[target.name]=sha(target)
            if blob['recipe']!=recipe:
                raise ValueError('changed fold')
            head=torch.nn.Linear(2048,1)
            head.load_state_dict(blob['weights'])
            videos[j].append(head(x[[ix[k] for k in va]]).detach().flatten().sigmoid())
        for seed,parts in scores.items():
            p=DEST/f'original_{seed}_{i}.pt'
            if sha(p)!=ref['files'][p.name]:
                raise ValueError('changed TCN')
            net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2))
            net.load_state_dict(torch.load(p,weights_only=True)['parameters'])
            parts.append(evaluate(net,controls['data'][0],va)[:,0])
    if sorted(order)!=list(ix):
        raise ValueError('incomplete OOF')
    y=y[order]
    seq,static=map(torch.cat,videos)
    trials=[]
    predictions=dict(order=order,sequence=seq.tolist(),static=static.tolist())
    for seed,parts in scores.items():
        a=torch.cat(parts)
        predictions[str(seed)]=a.tolist()
        trials.append(dict(seed=seed,motion=metrics(y,a),joint=paired(y,a,seq),joint_static=paired(y,a,static)))
    video=metrics(y,seq)
    still=metrics(y,static)
    passed=all(video[k]>still[k] and all(t['joint'][k]>t['motion'][k] for t in trials) for k in ('ba','auc'))
    dump(OUT/'predictions.json',predictions)
    report=dict(plan=sha(path),files=files,predictions=sha(OUT/'predictions.json'),trials=trials,
                video=video,static=still,diagnostic_only=True,passed=passed,windows=len(order),
                unique=data['unique'],peak_bytes=data['peak_bytes'],extract_seconds=data['elapsed'])
    dump(OUT/'report.json',report)
    print({k:v for k,v in report.items() if k!='files'})


if __name__=='__main__':
    run()
