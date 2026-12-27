"""E23e. Add only screened surface tracks to E23d, keep E23b probes unchanged."""
from collections import Counter
import argparse,time,statistics
import torch
from v3_extra_water import DEST,load_windows,cache_key,validate
from v3_extra_motion import check,CATALOG,SOURCE
from v3_ssl_expand import P,augment,probe
from v3_transfer import verify,check_lineage
from v3_split import protected,canonical
from v3_sources import dump
from run_v3 import read,sha,call

OUT=P/'E23e'
INTAKE=OUT/'intake.json'


def screened(reserved):
    intake=read(INTAKE)
    catalog={x['url'].split('/')[4]:x for x in read(CATALOG)}
    groups,hashes,ids=map(set,reserved)
    sessions=set()
    additions=[]
    counts=Counter()
    for r in intake['rows']:
        item=r['item']
        uid=item['uid']
        check(catalog[uid],read(SOURCE/(uid+'.json')),ids,hashes,groups)
        session=(item['taken'],item['location'])
        if session in sessions:raise ValueError('possible shared session')
        sessions.add(session)
        hashes.add(item['sha256'])
        ids.add(uid)
        path,windows=load_windows(item)
        context=DEST/'water'/(uid+'.json')
        cache=read(context)
        if sha(context)!=r['checksum'] or cache['key']!=cache_key(item):raise ValueError('stale context')
        validate(cache['rows'],windows)
        for evidence,w in zip(cache['rows'],windows,strict=True):
            counts[evidence['context']]+=1
            if evidence['context']=='consistent_water' and w['view']=='surface':
                additions.append(dict(**w,group=canonical('dvids:'+uid),source=item['sha256']))
    if counts!=intake['counts'] or len(ids)-len(reserved[2])!=intake['clips']:
        raise ValueError('incomplete intake')
    return additions


def train(seed,windows,reserved):
    parent=P/'E23d'/str(seed)
    original=P/'E23b'/str(seed)
    dest=OUT/str(seed)
    dest.mkdir(exist_ok=True)
    trials=[]
    code={p:sha(p) for p in ('scripts/v3_ssl_extra.py','scripts/v3_ssl_expand.py','scripts/pretrain_motion_tcn.py',
                             'scripts/train_paired_motion.py','scripts/v3_transfer.py')}
    for t in read(parent/'report.json')['folds']:
        i=t['fold']
        old,_=verify(seed,i,{},[],reserved)
        baseline=original/f'fold{i}.pt'
        if sha(baseline)!=read(original/'report.json')['folds'][i]['input_sha256']:raise ValueError('baseline changed')
        base=torch.load(baseline,weights_only=True)
        previous=torch.load(old.with_suffix('.pt'),weights_only=True)
        before=probe(torch.load(old,weights_only=True),base).mean().item()
        if abs(before-t['filtered'])>1e-5:raise ValueError('baseline probe drift')
        pack=augment(previous,windows)
        pack['code']=dict(pack['code'],E23e=code,intake=sha(INTAKE),parent=t['input_sha256'])
        groups,n=check_lineage(pack,{},[],reserved)
        path=dest/baseline.name
        target=path.with_suffix('.pth')
        if path.exists():
            saved=torch.load(path,weights_only=True)
            if not torch.equal(saved.pop('features'),pack['features']) or saved!={k:v for k,v in pack.items() if k!='features'}:
                raise ValueError('changed inputs')
        else:torch.save(pack,path)
        if not target.exists():
            start=time.monotonic()
            call('pretrain_motion_tcn','--encoder','surface','--out',target,'--data',path,'--device','cpu',
                 '--epochs',18,'--seed',seed)
            target.with_suffix('.seconds').write_text(str(time.monotonic()-start))
        model=torch.load(target,weights_only=True)
        log=read(target.with_suffix('.json'))
        if (model['data_sha256']!=sha(path) or model['validation_groups']!=base['validation_groups']
            or model['train_groups']!=groups or len(log['validation_loss'])!=18 or log['seed']!=seed
            or model['loss']!=min(log['validation_loss'])):raise ValueError('invalid training result')
        after=probe(model,base).mean().item()
        trials.append(dict(fold=i,previous=before,expanded=after,extra=len(pack['clips'])-len(previous['clips']),
                 train_frames=16*model['train_windows'],groups=len(groups),checksum=sha(target),input_sha256=sha(path),
                 seconds=float(target.with_suffix('.seconds').read_text())))
        print(seed,i,before,after,flush=True)
    summary=dict(seed=seed,diagnostic_only=True,supervised=0,blind=0,parent='E23d',code=code,intake=sha(INTAKE),
        variable='additional surface tracks screened by the same water prompts',
        hypothesis='Additional in-water tracks improve next-step prediction on unchanged E23b probe samples',
        metric='standardized next-step MAE',improved_folds=sum(t['expanded']<t['previous'] for t in trials),
        **{k:statistics.mean(t[k] for t in trials) for k in ('previous','expanded')})
    summary['screen_pass']=summary['expanded']<summary['previous'] and summary['improved_folds']>=3
    dump(dest/'report.json',dict(**summary,folds=trials))
    print(summary,flush=True)
    return summary


if __name__=='__main__':
    torch.set_num_threads(2)
    reserved=protected()
    windows=screened(reserved)
    print(len(windows),Counter(w['group'] for w in windows),flush=True)
    results=[train(42,windows,reserved)]
    if results[0]['screen_pass']:
        results.extend(train(seed,windows,reserved) for seed in (123,2026))
    dump(OUT/'summary.json',dict(diagnostic_only=True,supervised=0,blind=0,intake=sha(INTAKE),seeds=results,
        windows=len(windows),by_group=Counter(w['group'] for w in windows),
        **{k:statistics.mean(r[k] for r in results) for k in ('previous','expanded')}))
