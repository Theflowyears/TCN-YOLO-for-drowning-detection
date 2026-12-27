"""Pre-registered development selection. No automatic updates to inference configuration."""
import argparse
from dataclasses import asdict
from itertools import chain
from pathlib import Path
import json

from run_dual import metrics, labelled, digest, read, sha
from prepare_dual import canonical, components
from drone_rescue.inference.dual import associate, decide, grid
from scripts.historical_holdouts import protection
from scripts.train_video_clip_head import load_blocked_groups


def rank(candidate, base):
    y,r=candidate['yellow'],candidate['red']
    old=base['red']
    if not r['background_seconds'] or not r['events']:
        raise ValueError('need background and positive events')
    if r['false_per_minute']>min(old['false_per_minute'],1):
        return None
    if any(r.get(k,0)>old.get(k,0) for k in ('duplicate','wrong_target')):
        return None
    return (r['hits'],y['hits'],-y['false_alerts'],-(r['median_delay'] or 0))


def select(left,right,labels,baseline):
    refs=labelled(baseline,labels)
    baseline_scores=metrics(refs)
    groups={row['group'] for row in refs}
    if len({row['group'] for row in refs if row['events']})<3:
        raise ValueError('need at least three independent positive development groups')
    cases=[]
    for a,b,ref in zip(left,right,refs,strict=True):
        if any(a[k]!=b[k] or a[k]!=ref[k] for k in ('video_sha256','start_frame','end_frame','fps','frame_count')):
            raise ValueError('mismatched intervals')
        cases.append((ref,list(associate(a['evidence'],b['evidence']))))
    trials=[]
    for policy in grid():
        rows=[dict(ref,graded=decide(pairs,ref['fps'],ref['frame_count'],policy)) for ref,pairs in cases]
        m=metrics(rows)
        key=rank(m,baseline_scores)
        group_scores={g:metrics([r for r in rows if r['group']==g]) for g in sorted(groups)}
        trials.append(dict(policy=asdict(policy),metrics=m,by_group=group_scores,rank=key))
    feasible=[t for t in trials if t['rank'] is not None]
    chosen=max(feasible,key=lambda t:t['rank'],default=None)
    # Leave one source out and measure the policy selected without that source.
    held=[]
    for g in sorted(groups):
        keep=[r for r in refs if r['group']!=g]
        if not metrics(keep)['red']['background_seconds']:
            raise ValueError('development folds require background')
        train_base=metrics(keep)
        good=[]
        for trial in trials:
            policy=trial['policy']
            from drone_rescue.inference.dual import DualPolicy
            subset=[dict(ref,graded=decide(pairs,ref['fps'],ref['frame_count'],DualPolicy(**policy)))
                    for ref,pairs in cases if ref['group']!=g]
            key=rank(metrics(subset),train_base)
            if key is not None:
                good.append((key,trial))
        if not good:
            held.append(dict(group=g,policy=None))
            chosen=None
        else:
            _,win=max(good,key=lambda pair:pair[0])
            held.append(dict(group=g,policy=win['policy'],metrics=win['by_group'][g]))
    return dict(trials=trials,selected=chosen,heldout=held,baseline=baseline_scores)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('motion','semantic','baseline','development','registry','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    args=p.parse_args()
    labels=read(args.development)
    if not labels or any(r.get('split')!='development' or r.get('reviewed') is not True for r in labels):
        p.error('reviewed development data only')
    base=read(args.baseline)
    if base.get('diagnostic_only',True) or not base.get('lineage_verified') or not base.get('frozen'):
        p.error('no clean frozen B0')
    training=[json.loads(s) for s in args.registry.read_text().splitlines() if s.strip()]
    if not training or sha(args.registry)!=base.get('registry_sha256'):
        p.error('wrong frozen registry')
    arch=protection(Path('outputs/joint'),[])
    blocked=set(map(canonical,load_blocked_groups()))
    if arch['missing'] or any(canonical(r['group']) in blocked or r['video_sha256'] in arch['blocked']['hash'] for r in labels):
        p.error('historical or blind interval')
    group_rows=components([dict(r,split='train') for r in training if r['split']=='train']+
                          [dict(r,source_sha256=r['video_sha256']) for r in labels])
    for label,row in zip(labels,group_rows[-len(labels):],strict=True):
        label['group']=row['canonical_group']
    streams=[read(args.motion),read(args.semantic)]
    if any(d['checksum']!=digest(d['rows']) for d in streams):
        p.error('changed observations')
    result=select(streams[0]['rows'],streams[1]['rows'],labels,base)
    result['input_sha256']={k:sha(v) for k,v in vars(args).items() if k!='out'}
    with args.out.open('x') as f:
        json.dump(result,f,allow_nan=False)


if __name__=='__main__':
    main()
