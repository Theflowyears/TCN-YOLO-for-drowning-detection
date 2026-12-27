"""E23h. Cross-fit a masked motion encoder without historical supervised recordings."""
from collections import Counter
import json
from pathlib import Path
import statistics
import torch
from run_v3 import O,read,sha
from v3_sources import dump
from v3_ssl_screened import fit,protected,check_lineage
from v3_ssl_expand import P,augment,probe,WaterMotionStdKinTCN
from v3_surf_medium import original,BASE,SOURCE

DEST=P/'E23h'


def subset(data,remove,held):
    if set(remove)&set(held) or not set(held)<set(data['clips']):
        raise ValueError('invalid holdout')
    indices=[i for i,g in enumerate(data['clips']) if g not in remove]
    part=dict(data,features=data['features'][indices])
    for k in ('sources','clips','frames','track_ids'):
        part[k]=[data[k][i] for i in indices]
    part.update(validation_groups=sorted(held),source_groups=sorted(set(part['clips'])))
    return part


def folds(clips,dates):
    sizes=Counter(dates[g] for g in clips)
    buckets=[set() for _ in range(5)]
    for day,n in sorted(sizes.items(),key=lambda x:(-x[1],x[0])):
        if not day:
            raise ValueError('missing day')
        min(buckets,key=lambda b:sum(sizes[k] for k in b)).add(day)
    if not all(buckets):
        raise ValueError('insufficient dates')
    return [{g for g in set(clips) if dates[g] in b} for b in buckets]


def inputs(reserved):
    parent=P/'E23g/summary.json'
    path=P/'E23g/42/fold0.pt'
    record=read(parent)['trials'][0]['folds'][0]['E23g']
    if sha(parent)!=read(P/'E23g/audit.json')['source'] or sha(path)!=record['input_sha256']:
        raise ValueError('changed E23g data')
    data=torch.load(path,weights_only=True)
    history=O/'registry/tracks.jsonl'
    hashes={json.loads(s)['source_sha256'] for s in history.read_text().splitlines()}
    old={g for g,h in zip(data['clips'],data['sources'],strict=True) if h in hashes}
    audit=read(SOURCE/'audit.json')
    if (audit['manifest']!=sha(SOURCE/'manifest.json') or audit['reference']!=sha(O/'acquisition/dvids_overlap/report.json')
        or '756327' not in audit['candidates'] or '756327' in audit['flagged']):
        raise ValueError('changed surf intake')
    row=next(r for r in read(BASE/'report.json')['rows'] if r['uid']=='756327')
    eligible,_=original(row)
    raw=torch.load(BASE/'756327.pt',weights_only=True)
    new=[dict(**w,source=row['sha256'],group='dvids:756327') for w in raw['windows']
         if w['view']=='surface' and set(w['frames'])<=eligible]
    pack=augment(data,new)
    dates={}
    for g,h in set(zip(pack['clips'],pack['sources'],strict=True)):
        if g in old:continue
        uid=g.split(':')[1]
        paths=[O/'acquisition'/d/(uid+'.json') for d in ('dvids','dvids_extra','rescue_next','rescue_next/recent','rescue_surf')]
        p=next(p for p in paths if p.exists())
        meta=read(p)
        if (meta['sha256']!=h or h in hashes or not meta['rights'] or meta['status']!='pending_review'
            or meta['url'].split('/')[4]!=uid or sha(p.with_suffix('.mp4'))!=h):
            raise ValueError('invalid source '+uid)
        dates[g]=meta['taken'] if 'taken' in meta else meta['virin'][:6]
    from datetime import datetime
    dates={g:datetime.strptime(d,'%m.%d.%Y' if '.' in d else '%y%m%d').date().isoformat() for g,d in dates.items()}
    parts=folds([g for g in pack['clips'] if g not in old],dates)
    clean=subset(pack,old,parts[0])
    clean['code']={str(p):sha(p) for p in [Path(__file__),history,path,SOURCE/'audit.json',BASE/'report.json',
        'scripts/pretrain_motion_tcn.py','scripts/v3_ssl_screened.py','scripts/v3_ssl_expand.py','src/drone_rescue/temporal/tcn.py']}
    check_lineage(clean,{},[],reserved)
    return clean,parts,dates,sorted(old),len(new)


def evaluate(model,test,seed):
    torch.manual_seed(seed)
    net=WaterMotionStdKinTCN(feature_dim=32,hidden_dim=24,dropout=.5,dilations=(1,2))
    init={k:v for k,v in net.state_dict().items() if k in model['state_dict']}
    held=[g for g in test['clips'] if g in test['validation_groups']]
    scores={}
    for name,state in [('initial',init),('trained',model['state_dict'])]:
        errors=probe(dict(model,state_dict=state),test)
        if not torch.isfinite(errors).all():raise ValueError('nonfinite error')
        scores[name]={g:statistics.mean(e for k,e in zip(held,errors.tolist(),strict=True) if k==g) for g in sorted(set(held))}
    return scores


def run():
    torch.set_num_threads(2)
    reserved=protected()
    data,parts,dates,excluded,extra=inputs(reserved)
    plan=dict(diagnostic_only=True,approved_frames=0,blind=0,parent='E23g',excluded=excluded,
              hypothesis='Masked pretraining improves unseen-recording motion prediction over matched initialization',
              variable='encoder pretraining',metric='source macro standardized next-step MAE',
              dates=dates,parts=list(map(sorted,parts)),frames=16*len(data['clips']),added_windows=extra,code=data['code'])
    DEST.mkdir(exist_ok=True)
    p=DEST/'plan.json'
    if p.exists() and read(p)!=plan:raise ValueError('plan changed')
    dump(p,plan)
    print('sources',len(dates),'frames',plan['frames'],'new',extra,flush=True)
    trials=[]
    for seed in (42,123,2026):
        rows=[]
        for i,outer in enumerate(parts):
            val=parts[(i+1)%5]
            train=subset(data,outer,val)
            test=subset(data,val,outer)
            check_lineage(test,{},[],reserved)
            model,stats=fit(DEST/str(seed),i,seed,train,{},reserved)
            if set(model['source_groups'])&outer:raise ValueError('test contamination')
            scores=evaluate(model,test,seed)
            rows.append(dict(**stats,**scores))
            print(seed,i,stats['train_frames'],stats['validation_frames'],flush=True)
        means={k:statistics.mean(v for r in rows for v in r[k].values()) for k in ('initial','trained')}
        wins=sum(statistics.mean(r['trained'].values())<statistics.mean(r['initial'].values()) for r in rows)
        trials.append(dict(seed=seed,means=means,wins=wins,folds=rows))
        print(means,wins,flush=True)
        dump(DEST/'summary.json',dict(plan=sha(p),diagnostic_only=True,approved_frames=0,blind=0,trials=trials))
        if seed==42 and (wins<3 or means['trained']>=means['initial']):break


if __name__=='__main__':
    run()
