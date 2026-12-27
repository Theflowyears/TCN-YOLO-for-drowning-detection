"""Quantify context composition after actual fold sampling, counting unique raw frames only."""
from collections import Counter,defaultdict
import torch
from run_v3 import read,sha,O
from v3_sources import dump
from v3_water_context import screen,OUT,REV,PROMPTS


def audit():
    ctx=read(OUT/'context.json')
    if (ctx['source']!=sha(OUT/'report.json') or ctx['code']!=sha('scripts/v3_water_context.py')
        or ctx['teacher']!=REV or ctx['prompts']!=PROMPTS):raise ValueError('stale context')
    windows={}
    counts=defaultdict(Counter)
    for row in read(OUT/'report.json')['rows']:
        uid=row['uid']
        file=OUT/(uid+'.pt')
        if sha(file)!=row['digest']:raise ValueError('stale tracks')
        for w in torch.load(file,weights_only=True)['windows']:
            windows[uid,w['track'],w['frames'][0]]=(row['sha256'],tuple(w['frames']))
    labels={}
    for row in ctx['rows']:
        key=windows.pop((row['uid'],row['track'],row['first']))
        label=screen(row['scores'])
        if label!=row['context'] or key in labels:raise ValueError('context mismatch')
        labels[key]=label
        counts[row['uid']][label]+=1
    if windows or Counter(labels.values())!=ctx['counts']:raise ValueError('context coverage')
    folds=[]
    for seed in (42,123,2026):
        folder=O/'pretraining/E23c'/str(seed)
        per_seed=[]
        for r in read(folder/'report.json')['folds']:
            p=folder/f"fold{r['fold']}.pt"
            if sha(p)!=r['input_sha256']:raise ValueError('changed training data')
            data=torch.load(p,weights_only=True)
            subset=Counter()
            for h,f,g in zip(data['sources'],data['frames'],data['clips'],strict=True):
                k=(h,tuple(f))
                if k in labels:
                    if g in data['validation_groups']:raise ValueError('unexpected validation clip')
                    subset[labels[k]]+=1
            if sum(subset.values())!=r['extra']:raise ValueError('fold mismatch')
            per_seed.append(subset)
        if folds and folds!=per_seed:raise ValueError('sampling differs by seed')
        folds=per_seed
    result=dict(diagnostic_only=True,source_sha256=sha(OUT/'context.json'),counts=ctx['counts'],
                by_source=dict(counts),extra_windows_by_fold=folds,supervised=0,blind=0)
    dump(OUT/'composition.json',result)
    print(result['counts'],folds)


if __name__=='__main__':audit()
