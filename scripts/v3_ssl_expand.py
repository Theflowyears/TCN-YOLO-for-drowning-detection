"""E23c. Add new unlabeled tracks to training only. Freeze E23b validation and linear probe inputs."""
from collections import Counter
from pathlib import Path
import json,random,statistics,time
import torch
from run_v3 import O,ROOT,sha,read,call
from v3_dvids_motion import OUT,D,CAT,media
from historical_holdouts import protection
from prepare_dual import canonical
from triage_local_dvids import BLIND_CANDIDATES
from train_paired_motion import WaterMotionStdKinTCN,_load_encoder_weights

P=O/'pretraining'


def extra():
    catalog={r['url'].split('/')[4]:r for r in read(CAT)}
    history=protection(ROOT/'outputs/joint')
    if history['missing']:raise ValueError('incomplete historical evaluation')
    reserved=history['blocked']
    blocked=set(map(canonical,reserved['group']))
    used=set(reserved['hash'])
    used.update(json.loads(line)['sha'] for line in (O/'registry/sources.jsonl').read_text().splitlines())
    windows=[]
    for r in read(OUT/'report.json')['rows']:
        uid=r['uid']
        group=canonical('dvids:'+uid)
        if group in blocked or uid in BLIND_CANDIDATES or uid in reserved['video']:
            raise ValueError('reserved source '+uid)
        path=OUT/(uid+'.pt')
        meta=D/(uid+'.json')
        info=read(meta)
        if (sha(path)!=r['digest'] or sha(meta)!=r['metadata'] or media(catalog[uid])!=info['media']
            or info['sha256']!=r['sha256'] or info['status']!='pending_review'
            or sha(ROOT/info['path'])!=r['sha256'] or r['sha256'] in used):
            raise ValueError('unverified clip')
        used.add(r['sha256'])
        data=torch.load(path,weights_only=True)
        if data['key'][0]!=r['metadata'] or not data['diagnostic_only']:raise ValueError('invalid features')
        for w in data['windows']:
            if w['view']=='surface':windows.append(dict(**w,group=group,source=r['sha256']))
    return windows


def augment(base,windows):
    groups=base['clips']
    held=base['validation_groups']
    train=Counter(g for g in groups if g not in held)
    if set(groups)&{w['group'] for w in windows} or set(base['sources'])&{w['source'] for w in windows}:
        raise ValueError('new source overlaps original folds')
    # Preserve every original example. Add at most 15% of the original training count per new source.
    cap=int(.15*sum(train.values()))
    add=[]
    selected=Counter()
    rng=random.Random(42)
    for w in rng.sample(windows,len(windows)):
        if selected[w['group']]<cap:
            selected[w['group']]+=1
            add.append(w)
    if not add:raise ValueError('no independent extra windows')
    if any(w['x'].shape!=(16,32) or not torch.isfinite(w['x']).all() for w in add):
        raise ValueError('invalid motion features')
    packed=dict(base,features=torch.cat([base['features'],torch.stack([w['x'] for w in add])]))
    for field,k in [('clips','group'),('frames','frames'),('sources','source'),('track_ids','track')]:
        packed[field]=base[field]+[w[k] for w in add]
    packed['source_groups']=sorted(set(packed['clips']))
    seen=set()
    for source,frames in zip(packed['sources'],packed['frames'],strict=True):
        if len(frames)!=16 or any(b<=a for a,b in zip(frames,frames[1:])) or any((source,f) in seen for f in frames):
            raise ValueError('repeated source frame')
        seen.update((source,f) for f in frames)
    return packed


@torch.no_grad()
def probe(model,base):
    # Predict the last observation from only the preceding 15 steps. Same probe data for both encoders.
    net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2),dropout=.5).eval()
    _load_encoder_weights(net,model['state_dict'])
    for k in ('feat_mean','feat_std'):getattr(net,k).copy_(model['train_only_norm'][k])
    x=base['features']
    tr=torch.tensor([g not in base['validation_groups'] for g in base['clips']])
    z=net.encode(x[:,:-1])[0][:,-1].double()
    z=(z-z[tr].mean(0))/z[tr].std(0).clamp_min(.01)
    y=x[:,-1].double()
    y=(y-y[tr].mean(0))/y[tr].std(0).clamp_min(.02)
    w=torch.linalg.solve(z[tr].T@z[tr]+torch.eye(z.shape[1]),z[tr].T@y[tr])
    return (z[~tr]@w-y[~tr]).abs().mean(1)


def run(seed=42):
    torch.set_num_threads(2)
    old=P/'E23b'/str(seed)
    out=P/'E23c'/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    parent=read(old/'report.json')
    if any(sha(p)!=h for p,h in parent['code'].items()):raise ValueError('baseline code changed')
    rows=extra()
    trials=[]
    for item in parent['folds']:
        i=item['fold']
        data=old/f'fold{i}.pt'
        origin=data.with_suffix('.pth')
        if sha(data)!=item['input_sha256'] or sha(origin)!=item['checksum']:raise ValueError('baseline changed')
        base=torch.load(data,weights_only=True)
        pack=augment(base,rows)
        pack['code']=dict(base['code'],expand=sha(__file__),extraction=sha('scripts/v3_dvids_motion.py'))
        dest=out/data.name
        target=out/origin.name
        if dest.exists():
            prior=torch.load(dest,weights_only=True)
            if not torch.equal(prior.pop('features'),pack['features']) or prior!={k:v for k,v in pack.items() if k!='features'}:
                raise ValueError('changed experiment inputs')
        else:torch.save(pack,dest)
        if not target.exists():
            start=time.monotonic()
            call('pretrain_motion_tcn','--encoder','surface','--out',target,'--data',dest,'--device','cpu',
                 '--epochs',18,'--seed',seed)
            target.with_suffix('.seconds').write_text(str(time.monotonic()-start))
        model=torch.load(target,weights_only=True)
        history=read(target.with_suffix('.json'))
        if (model['data_sha256']!=sha(dest) or model['validation_groups']!=base['validation_groups']
            or len(history['validation_loss'])!=18 or history['seed']!=seed or model['loss']!=history['best']):
            raise ValueError('invalid checkpoint')
        a=probe(torch.load(origin,weights_only=True),base)
        b=probe(model,base)
        trials.append(dict(fold=i,checksum=sha(target),input_sha256=sha(dest),validation=len(a),
                           extra=len(pack['clips'])-len(base['clips']),validation_groups=base['validation_groups'],
                           previous=a.mean().item(),expanded=b.mean().item(),seconds=float(target.with_suffix('.seconds').read_text())))
    summary=dict(seed=seed,diagnostic_only=True,supervised=0,blind=0,new_available_surface_frames=16*len(rows),
                 parent='E23b',variable='add unlabeled DVIDS tracks to training only',
                 hypothesis='Added tracks improve standardized next-step motion prediction on unchanged folds',
                 new_groups=len(set(w['group'] for w in rows)),extract_report_sha256=sha(OUT/'report.json'),
                 per_fold_added_frames=[t['extra']*16 for t in trials],
                 previous_mae=statistics.mean(t['previous'] for t in trials),
                 expanded_mae=statistics.mean(t['expanded'] for t in trials),
                 improved_folds=sum(t['previous']>t['expanded'] for t in trials),
                 metric='Mean fold standardized next-step MAE. No behavior labels or accuracy claims.')
    (out/'report.json').write_text(json.dumps(dict(**summary,folds=trials),indent=2,allow_nan=False))
    print(summary)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=(42,123,2026),default=42)
    run(parser.parse_args().seed)
