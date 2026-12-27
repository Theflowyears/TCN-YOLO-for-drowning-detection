"""E23b. Surface-only, source-held-out masked motion reconstruction. Never use as supervised evidence."""
import argparse
from collections import Counter,defaultdict
import inspect
import json
from pathlib import Path
import statistics
import time
import torch

from v3_ssl import P,O,corpus,sha,canonical,MOTION_PROFILE
from v3_pair import load_blocked_groups
from train_dual import limit
from train_paired_motion import WaterMotionStdKinTCN,_load_encoder_weights
from run_v3 import read,call


def disjoint(windows):
    # Earliest finishing window is the maximum cardinality interval schedule per recording.
    used=set()
    last=-1
    result=[]
    for w in sorted(windows,key=lambda w:(w['frames'][-1],str(w['track']))):
        f=w['frames']
        if len(f)!=16 or any(a>=b for a,b in zip(f,f[1:])):
            raise ValueError('invalid clock')
        if f[0]<=last:continue
        if used.intersection(f):raise ValueError('frame reused')
        last=f[-1]
        result.append(w)
        used.update(f)
    return result


def inventory():
    blocked=set(map(canonical,load_blocked_groups()))
    by_group=defaultdict(list)
    import v3_ssl
    weights=Path('../drone-rescue-detection/yolo26n.pt')
    for src,intervals in corpus():
        g=canonical(src['group'])
        if g in blocked:raise ValueError('source blocked')
        d=torch.load(P/(src['video_id']+'.pt'),map_location='cpu',weights_only=True)
        if d['key']!=(src['sha256'],sha(weights),sha(v3_ssl.__file__),intervals) or d['group']!=g:
            raise ValueError('cache provenance mismatch')
        for w in disjoint([r for r in d['windows'] if r['view']=='surface']):
            if any(a<=f<b for f in w['frames'] for a,b in intervals):raise ValueError('supervision overlap')
            by_group[g].append(dict(w,group=g,source=src['sha256']))
    return by_group


def partitions(groups,k=5):
    if len(groups)<k:raise ValueError('too few groups')
    folds=[[] for _ in range(k)]
    for i,g in enumerate(sorted(groups,key=lambda g:(-len(groups[g]),g))):
        # Distribute sources by size, avoiding folds containing only one large group.
        block,index=divmod(i,k)
        folds[k-index-1 if block%2 else index].append(g)
    for held in folds:
        train=[w for g in sorted(groups) if g not in held for w in groups[g]]
        ids=limit([r['group'] for r in train])
        valid=[w for g in held for w in groups[g]]
        selected=[train[i] for i in ids]
        sizes=Counter(w['group'] for w in selected)
        if len(sizes)<7 or max(sizes.values())>.15*len(selected) or not valid:
            raise ValueError('unbalanced fold')
        yield selected,valid


def run(seed=42):
    groups=inventory()
    out=P/'E23b'/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    trials=[]
    code={str(p):sha(p) for p in map(Path,[__file__,'scripts/pretrain_motion_tcn.py',
          'src/drone_rescue/temporal/tcn.py','scripts/train_dual.py','scripts/v3_pair.py'])}
    for i,(train,val) in enumerate(partitions(groups)):
        all_rows=train+val
        ids=[(w['source'],f) for w in all_rows for f in w['frames']]
        if len(set(ids))!=len(ids):raise ValueError('non-unique input')
        held=sorted({w['group'] for w in val})
        clips=[w['group'] for w in all_rows]
        data=dict(diagnostic_only=True,features=torch.stack([w['x'] for w in all_rows]),clips=clips,
            view='surface',validation_groups=held,source_groups=sorted(set(clips)),
            sources=[w['source'] for w in all_rows],frames=[w['frames'] for w in all_rows],
            track_ids=[w['track'] for w in all_rows],feature_profile=MOTION_PROFILE,code=code)
        pack=out/f'fold{i}.pt'
        target=out/f'fold{i}.pth'
        if pack.exists():
            prev=torch.load(pack,weights_only=True)
            x=prev.pop('features')
            if not torch.equal(x,data['features']) or prev!={k:v for k,v in data.items() if k!='features'}:
                raise ValueError('allocate new experiment for changed code or input')
        else:torch.save(data,pack)
        if not target.exists():
            start=time.monotonic()
            call('pretrain_motion_tcn','--encoder','surface','--out',target,'--data',pack,'--device','cpu',
                 '--epochs',18,'--seed',seed)
            (out/f'fold{i}.seconds').write_text(str(time.monotonic()-start))
        model=torch.load(target,weights_only=True,map_location='cpu')
        history=read(target.with_suffix('.json'))
        if (model['encoder']!='WaterMotionStdKinTCN' or model['hidden_dim']!=24 or
            model['data_sha256']!=sha(pack) or model['validation_groups']!=held or
            history['seed']!=seed or len(history['validation_loss'])!=18 or model['loss']!=history['best']):
            raise ValueError('incompatible checkpoint')
        net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2),dropout=.5).eval()
        _load_encoder_weights(net,model['state_dict'])
        net.fit_feature_norm(data['features'][:len(train)])
        for k in ('feat_mean','feat_std'):
            torch.testing.assert_close(getattr(net,k),model['train_only_norm'][k])
        with torch.no_grad():
            seq,_=net.encode(data['features'][len(train):])
            if not torch.isfinite(seq).all():raise ValueError('invalid encoding')
        trials.append(dict(fold=i,validation_groups=held,train_groups=model['train_groups'],train=len(train),
            validation=len(val),initial=history['initial_loss'],final=history['validation_loss'][-1],
            checksum=sha(target),input_sha256=sha(pack),seconds=float((out/f'fold{i}.seconds').read_text()),
            transfer_checked=True))
    summary=dict(diagnostic_only=True,seed=seed,folds=trials,independent_groups=len(groups),
        unique_original_frames=16*sum(len(v) for v in groups.values()),
        all_improved=all(t['final']<t['initial'] for t in trials),
        mean_initial=statistics.mean(t['initial'] for t in trials),
        mean_final=statistics.mean(t['final'] for t in trials),code=code)
    (out/'report.json').write_text(json.dumps(summary,indent=2))
    print({k:v for k,v in summary.items() if k not in ('folds','code')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=[42,123,2026],default=42)
    run(parser.parse_args().seed)
