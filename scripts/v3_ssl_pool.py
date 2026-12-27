"""E23i: add disjoint, independently localized pool motions to E23h training only."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import statistics
import torch
from v3_ssl_disjoint import inputs, protected, subset, fit, evaluate, augment, DEST as BASE
from v3_concurrent_person import DEST, read, dump, sha, source, assess, stats, summarize, REVIEW
from run_v3 import O, concurrent_files
from v3_ssl_disjoint import WaterMotionStdKinTCN

OUT=BASE.parent/'E23i'
POOL=DEST/'rescue_pool'
PERSON=POOL/'person_cuda'


def select(rows, excluded, cap=32):
    frames=set()
    counts=Counter()
    chosen=[]
    for w in sorted(rows,key=lambda w:(-w['votes'],w['group'],w['frames'][0],w['track'])):
        keys={(w['source'],f) for f in w['frames']}
        if w['day'] in excluded or counts[w['day']]>=cap or keys & frames:
            continue
        chosen.append(w)
        frames.update(keys)
        counts[w['day']]+=1
    return chosen


def additions(dates):
    list(concurrent_files(O,'rescue_pool'))
    p=PERSON/'report.json'
    report=read(p)
    context=POOL/'water/report.json'
    if (report['code']!=sha(Path(__file__).with_name('v3_concurrent_person.py'))
            or report['context']!=sha(context) or report['approved_frames'] or report['blind']):
        raise ValueError('stale screening')
    candidates=[]
    for rec,r in zip(report['rows'],read(context)['rows'],strict=True):
        uid=rec['uid']
        row,meta,audit=source('rescue_pool',uid)
        day=datetime.strptime(row['taken'],'%m.%d.%Y').date().isoformat()
        cache=PERSON/(uid+'.json')
        raw=read(cache)
        data=torch.load(POOL/(uid+'.pt'),weights_only=True)
        if (r['uid']!=uid or rec['cache']!=sha(cache) or raw['key']!=dict(source=row['sha256'],
            model=REVIEW,review=report['code'],device='cuda:0') or data['key']['source']!=row['sha256']
            or data['key']['metadata']!=meta or data['key']['audit']!=audit):
            raise ValueError('wrong screening record')
        if data['key']!=read(POOL/(uid+'.json'))['key'] or data['diagnostic_only'] is not True:
            raise ValueError('changed input provenance')
        stats(data,'new')
        water=summarize(data,read(POOL/'water'/(uid+'.json'))['rows'])['new']
        if water!=r['new']:raise ValueError('context drift')
        windows=[w for w,c in zip(data['new'],water['records'],strict=True) if c['context']=='consistent_water']
        if assess(windows,data['observations'],raw['people'])!=rec['new']:
            raise ValueError('changed person support')
        for w,v in zip(windows,rec['new'],strict=True):
            if v['eligible'] and w['view']=='surface':
                candidates.append(dict(**w,source=row['sha256'],group='dvids:'+uid,day=day,votes=v['votes']))
    return select(candidates,set(dates.values()))


def run():
    torch.set_num_threads(2)
    reserved=protected()
    data,parts,dates,_,_=inputs(reserved)
    parent=read(BASE/'summary.json')
    if (sha(BASE/'summary.json')!=read(BASE/'verified.json')['report']
        or parent['plan']!=sha(BASE/'plan.json') or read(BASE/'plan.json')['dates']!=dates
        or read(BASE/'plan.json')['parts']!=list(map(sorted,parts))):
        raise ValueError('changed E23h folds')
    windows=additions(dates)
    code=dict(data['code'])
    for path in [Path(__file__),PERSON/'report.json',BASE/'verified.json',Path('scripts/v3_concurrent_person.py')]:
        code[str(path)]=sha(path)
    plan=dict(parent='E23h',variable='add screened pool training windows only',
              hypothesis='Additional pool sequences decrease source macro next-step MAE on unchanged outer folds',
              gate='lower MAE and at least three fold wins at seed 42',diagnostic_only=True,approved_frames=0,blind=0,
              days=Counter(w['day'] for w in windows),sources=Counter(w['group'] for w in windows),
              additional_frames=len(windows)*16,code=code)
    OUT.mkdir(exist_ok=True)
    path=OUT/'plan.json'
    if path.exists() and read(path)!=plan:raise ValueError('experiment changed')
    if not windows:raise ValueError('no eligible pool windows')
    dump(path,plan)
    print(plan['sources'],plan['additional_frames'],flush=True)
    trials=[]
    files={}
    for seed,baseline in zip((42,123,2026),parent['trials'],strict=True):
        if seed!=baseline['seed']:raise ValueError('wrong control')
        rows=[]
        for i,outer in enumerate(parts):
            val=parts[(i+1)%5]
            train=augment(subset(data,outer,val),windows)
            train['code']=code
            if len(train['clips'])!=len(data['clips'])-sum(g in outer for g in data['clips'])+len(windows):
                raise ValueError('unplanned subsampling')
            model,info=fit(OUT/str(seed),i,seed,train,{},reserved)
            if outer&set(model['source_groups']):raise ValueError('test contamination')
            test=subset(data,val,outer)
            control=baseline['folds'][i]
            base=BASE/str(seed)/f'fold{i}.pth'
            if sha(base)!=control['checksum'] or control['validation_frames']!=info['validation_frames']:
                raise ValueError('changed control')
            checkpoint=OUT/str(seed)/f'fold{i}.pth'
            files[checkpoint.relative_to(OUT).as_posix()]=sha(checkpoint)
            net=WaterMotionStdKinTCN(hidden_dim=24,dilations=(1,2))
            net.fit_feature_norm(train['features'][[g not in val for g in train['clips']]])
            for k in ('feat_mean','feat_std'):
                torch.testing.assert_close(model['train_only_norm'][k],getattr(net,k))
            old=control['trained']
            if evaluate(torch.load(base,weights_only=True),test,seed)['trained']!=old:
                raise ValueError('control replay mismatch')
            new=evaluate(model,test,seed)['trained']
            if set(old)!=outer or set(new)!=outer:raise ValueError('unpaired sources')
            rows.append(dict(**info,old=old,new=new))
            print(seed,i,statistics.mean(old.values()),statistics.mean(new.values()),flush=True)
        means={k:statistics.mean(x for r in rows for x in r[k].values()) for k in ('old','new')}
        wins=sum(statistics.mean(r['new'].values())<statistics.mean(r['old'].values()) for r in rows)
        passed=wins>=3 and means['new']<means['old']
        trials.append(dict(seed=seed,means=means,wins=wins,passed=passed,folds=rows))
        print(means,wins,flush=True)
        dump(OUT/'summary.json',dict(plan=sha(path),diagnostic_only=True,approved_frames=0,blind=0,trials=trials))
        if seed==42 and not passed:break
    means={k:statistics.mean(t['means'][k] for t in trials) for k in ('old','new')}
    dump(OUT/'verified.json',dict(summary=sha(OUT/'summary.json'),files=files,verified=len(files),
        diagnostic_only=True,approved_frames=0,blind=0,means=means,
        accepted_for_transfer=len(trials)==3 and means['new']<means['old'] and sum(t['passed'] for t in trials)>=2))


if __name__=='__main__':
    run()
