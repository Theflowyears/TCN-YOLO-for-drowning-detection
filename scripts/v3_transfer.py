"""Verify E23d before supervised transfer. SSL validation also influenced checkpoint selection."""
from collections import Counter
import json
import torch
from run_v3 import O,read,sha
from prepare_dual import canonical,components
from train_paired_motion import WaterMotionStdKinTCN,_load_encoder_weights,MOTION_PROFILE


def check_lineage(data,approved,partition,reserved):
    excluded,hashes,ids=reserved
    seen=set()
    owners={}
    held=set(map(canonical,data['validation_groups']))
    train=Counter()
    ssl=[]
    for h,g,frames in zip(data['sources'],data['clips'],data['frames'],strict=True):
        g=canonical(g)
        uid=g.removeprefix('dvids:')
        if not g.startswith('dvids:') or not uid.isdigit() or g in excluded or h in hashes or uid in ids:
            raise ValueError('reserved or unknown SSL source')
        if owners.setdefault(h,g)!=g:raise ValueError('conflicting SSL source')
        if g not in held:train[g]+=1
        if (len(frames)!=16 or any(type(f)!=int or f<0 for f in frames)
            or any(a>=b for a,b in zip(frames,frames[1:]))):
            raise ValueError('invalid SSL window')
        for f in frames:
            if (h,f) in seen:raise ValueError('repeated SSL frame')
            seen.add((h,f))
    if not held or not held<=set(owners.values()) or len(train)<7 or max(train.values())>.15*sum(train.values()):
        raise ValueError('invalid SSL split')
    for h,g in owners.items():
        ssl.append(dict(source_sha256=h,group=g,video_id=g.split(':')[1],split='train'))
    components(ssl+[dict(r) for r in partition])
    for h,_,f in approved:
        if (h,f) in seen:raise ValueError('supervision overlaps SSL frame')
    return sorted(train),len(seen)


def verify(seed,fold,approved,partition,reserved):
    folder=O/'pretraining/E23d'/str(seed)
    report=read(folder/'report.json')
    if (report['seed']!=seed or report['diagnostic_only'] is not True
        or report['context']!=sha(O/'pretraining/dvids_new/context.json')
        or report['extract_report_sha256']!=sha(O/'pretraining/dvids_new/report.json')
        or sorted(t['fold'] for t in report['folds'])!=list(range(5))):
        raise ValueError('stale E23d inventory')
    trial=next(t for t in report['folds'] if t['fold']==fold)
    path=folder/f'fold{fold}.pth'
    inputs=path.with_suffix('.pt')
    if sha(path)!=trial['checksum'] or sha(inputs)!=trial['input_sha256']:
        raise ValueError('changed E23d checkpoint or inputs')
    enc=torch.load(path,map_location='cpu',weights_only=True)
    data=torch.load(inputs,map_location='cpu',weights_only=True)
    groups,n=check_lineage(data,approved,partition,reserved)
    x=data['features']
    if (enc['data_sha256']!=trial['input_sha256'] or enc['train_groups']!=groups
        or enc['validation_groups']!=data['validation_groups'] or enc['source_groups']!=sorted(set(data['clips']))
        or enc['encoder']!='WaterMotionStdKinTCN' or enc['hidden_dim']!=24 or tuple(enc['dilations'])!=(1,2)
        or enc['feature_profile']!=MOTION_PROFILE or data['feature_profile']!=MOTION_PROFILE
        or data['view']!='surface' or x.shape!=(len(data['clips']),16,32) or not torch.isfinite(x).all()):
        raise ValueError('E23d lineage or architecture mismatch')
    net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2),dropout=.5).eval()
    if not all(k.startswith(('input_norm.','projection.','blocks.')) for k in enc['state_dict']):
        raise ValueError('unexpected pretrained classification weights')
    _load_encoder_weights(net,enc['state_dict'])
    train=x[[g in groups for g in data['clips']]]
    net.fit_feature_norm(train)
    for k in ('feat_mean','feat_std'):
        torch.testing.assert_close(getattr(net,k),enc['train_only_norm'][k])
    # Check both paths without assigning any labels or updating weights.
    window,step=net(train[:4],torch.ones((4,16),dtype=torch.bool))
    if not torch.isfinite(window).all() or not torch.isfinite(step).all():raise ValueError('nonfinite output')
    for y in (window,step):
        grads=torch.autograd.grad(y.square().mean(),tuple(net.projection.parameters()),retain_graph=True)
        if not any(g.abs().sum()>0 for g in grads) or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError('disconnected encoder')
    return path,dict(seed=seed,fold=fold,initial_sha256=trial['checksum'],input_sha256=trial['input_sha256'],
                     ssl_frames_including_validation=n,train_groups=groups,validation_groups=enc['validation_groups'],
                     probe='forward and gradient only, no classification labels',normalization='refit on supervised training mask')


def main():
    from v3_split import protected
    reserved=protected()
    hashes={r['id']:r['source_sha256'] for r in map(json.loads,(O/'registry/tracks.jsonl').read_text().splitlines())}
    approved={(hashes[r['track']],r['track'],r['frame']):None for r in
              map(json.loads,(O/'registry/frames.jsonl').read_text().splitlines())}
    torch.set_num_threads(2)
    rows=[]
    for seed in (42,123,2026):
        for fold in range(5):
            _,item=verify(seed,fold,approved,[],reserved)
            rows.append(item)
    result=dict(diagnostic_only=True,supervised_training=False,checked_slots=len(approved),verified=len(rows),
                code=sha(__file__),checks=rows)
    (O/'reports/E23d_transfer.json').write_text(json.dumps(result,indent=2))
    print(len(rows),'checkpoints checked against',len(approved),'historical track/frame slots')


if __name__=='__main__':main()
