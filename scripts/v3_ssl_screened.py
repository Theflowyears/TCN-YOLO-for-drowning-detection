"""E23f/g. Compare water-context expansion after removing unscanned and flagged originals."""
from collections import Counter
import json
import statistics
import time
import torch
from v3_ssl_expand import P, augment, probe
from v3_transfer import check_lineage, verify
from v3_split import protected, canonical
from v3_extra_water import validate, cache_key
from v3_sources import dump
from v3_overlap_folds import REPORT
from train_dual import limit
from run_v3 import O, read, sha, call


def screened_subset(pack, allowed):
    keep=[i for i,h in enumerate(pack['sources']) if h in allowed]
    held=set(pack['validation_groups'])
    val=[i for i in keep if pack['clips'][i] in held]
    train=[i for i in keep if pack['clips'][i] not in held]
    if not train or not val:
        raise ValueError('empty screened partition')
    selected=limit([pack['clips'][i] for i in train])
    indices=sorted([train[j] for j in selected]+val)
    result=dict(pack,features=pack['features'][indices])
    for k in ('clips','sources','track_ids','frames'):
        result[k]=[pack[k][i] for i in indices]
    result['validation_groups']=sorted({pack['clips'][i] for i in val})
    result['source_groups']=sorted(set(result['clips']))
    return result


def intake():
    report=read(REPORT)
    if sha(REPORT)!=read(O/'reports/overlap_folds.json')['source']:
        raise ValueError('rerun overlap audit')
    allowed={r['sha256']:uid for uid,r in report['rows'].items() if uid not in report['flagged_ids']}
    windows=[]
    sessions=set()
    evidence={}
    for name in ('dvids_extra','rescue_next'):
        folder=P/name
        path=folder/'report.json'
        evidence[name]=sha(path)
        for row in read(path)['rows']:
            uid=row['uid']
            if uid in report['flagged_ids']:continue
            h=row['sha256']
            if allowed.get(h)!=uid:raise ValueError('unscanned clip')
            session=(row['taken'],row['location'])
            if not all(session) or session in sessions:raise ValueError('uncertain session '+uid)
            sessions.add(session)
            data=folder/(uid+'.pt')
            context=(folder/'water' if name=='dvids_extra' else folder)/(uid+'.json')
            origin=O/'acquisition'/report['rows'][uid]['collection']
            if (sha(data)!=row['digest'] or sha(origin/(uid+'.json'))!=row['metadata']
                or sha(origin/(uid+'.mp4'))!=h):raise ValueError('source mismatch')
            cache=read(context)
            item={k:v for k,v in row.items() if k not in ('counts','context_digest')}
            if cache['key']!=cache_key(item):raise ValueError('screen mismatch')
            ws=sorted(torch.load(data,weights_only=True)['windows'],key=lambda w:w['frames'][0])
            validate(cache['rows'],ws)
            evidence[uid]=sha(context)
            for w,r in zip(ws,cache['rows'],strict=True):
                if w['view']=='surface' and r['context']=='consistent_water':
                    windows.append(dict(**w,source=h,group=canonical('dvids:'+uid)))
    return allowed,windows,evidence


def fit(folder,i,seed,pack,approved,reserved):
    groups,n=check_lineage(pack,approved,[],reserved)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'fold{i}.pt'
    model=path.with_suffix('.pth')
    if path.exists():
        saved=torch.load(path,weights_only=True)
        if not torch.equal(saved.pop('features'),pack['features']) or saved!={k:v for k,v in pack.items() if k!='features'}:
            raise ValueError('changed frozen experiment')
    else:
        torch.save(pack,path)
    if not model.exists():
        start=time.monotonic()
        temp=folder/f'pending{i}.pth'
        call('pretrain_motion_tcn','--encoder','surface','--out',temp,'--data',path,'--device','cpu',
             '--epochs',18,'--seed',seed)
        model.with_suffix('.seconds').write_text(str(time.monotonic()-start))
        temp.with_suffix('.json').replace(model.with_suffix('.json'))
        temp.rename(model)
    result=torch.load(model,weights_only=True)
    log=read(model.with_suffix('.json'))
    if (result['data_sha256']!=sha(path) or result['validation_groups']!=pack['validation_groups']
        or result['train_groups']!=groups or len(log['validation_loss'])!=18 or log['seed']!=seed
        or result['loss']!=min(log['validation_loss'])):raise ValueError('invalid result')
    return result,dict(fold=i,train_frames=16*result['train_windows'],validation_frames=16*result['validation_windows'],
                       checksum=sha(model),input_sha256=sha(path),groups=len(groups),
                       seconds=float(model.with_suffix('.seconds').read_text()))


def run():
    torch.set_num_threads(2)
    reserved=protected()
    hashes={r['id']:r['source_sha256'] for r in map(json.loads,(O/'registry/tracks.jsonl').read_text().splitlines())}
    approved={(hashes[r['track']],r['track'],r['frame']):None for r in
              map(json.loads,(O/'registry/frames.jsonl').read_text().splitlines())}
    allowed,windows,evidence=intake()
    deps={p:sha(p) for p in (__file__,'scripts/pretrain_motion_tcn.py','scripts/v3_ssl_expand.py',
           'scripts/train_dual.py','src/drone_rescue/temporal/tcn.py')}
    settings=dict(diagnostic_only=True,supervised=0,blind=0,comparison=['E23f','E23g'],parent='E23d',
        hypothesis='Additional water-context tracks improve next-step MAE after source quarantine',
        variable='additional K5 water-context windows in training only',overlap=sha(REPORT),
        intake=evidence,code=deps,available_windows=len(windows))
    trials=[]
    for seed in (42,123,2026):
        scores=[]
        for i in range(5):
            old,_=verify(seed,i,approved,[],reserved)
            path=old.with_suffix('.pt')
            base=screened_subset(torch.load(path,weights_only=True),allowed)
            base['code']=dict(base['code'],screened=deps,overlap=sha(REPORT),parent=sha(path))
            extra=augment(base,windows)
            extra['code']=dict(extra['code'],intake=evidence)
            if any(g in base['validation_groups'] for g in extra['clips'][len(base['clips']):]):
                raise ValueError('validation changed')
            results={}
            for exp,data in [('E23f',base),('E23g',extra)]:
                net,stats=fit(P/exp/str(seed),i,seed,data,approved,reserved)
                errors=probe(net,base)
                if not torch.isfinite(errors).all():raise ValueError('nonfinite probe error')
                held=[g for g in base['clips'] if g in base['validation_groups']]
                by_group={g:statistics.mean(e for k,e in zip(held,errors.tolist(),strict=True) if k==g) for g in sorted(set(held))}
                results[exp]=dict(**stats,mae=float(errors.mean()),by_group=by_group)
            scores.append(results)
            print(seed,i,results['E23f']['mae'],results['E23g']['mae'],flush=True)
        means={k:statistics.mean(f[k]['mae'] for f in scores) for k in ('E23f','E23g')}
        improved=sum(f['E23g']['mae']<f['E23f']['mae'] for f in scores)
        trials.append(dict(seed=seed,means=means,improved=improved,folds=scores))
        if seed==42 and (improved<3 or means['E23g']>=means['E23f']):break
    means={k:statistics.mean(t['means'][k] for t in trials) for k in ('E23f','E23g')}
    print(means,flush=True)
    dump(P/'E23g/summary.json',dict(**settings,means=means,seeds=len(trials),trials=trials,
         screening_pass=len(trials)==3 and means['E23g']<means['E23f']))


if __name__=='__main__':run()
