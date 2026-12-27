"""Reconcile historical SSL fold inputs with verified local video identities; no training."""
import json,hashlib
from collections import defaultdict
from reset_inventory import V3,OUT

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def lines(p):
    return list(map(json.loads,p.read_text(encoding='utf-8-sig').splitlines()))

def audit():
    import torch
    assets=lines(OUT/'source_hashes.jsonl')
    videos={x['sha256']:x for x in assets}
    reg=V3/'registry'
    tracks={r['id']:r['source_sha256'] for r in lines(reg/'tracks.jsonl')}
    old={(tracks[w['track']],i) for w in lines(reg/'windows.jsonl') for i in json.loads(w['frame_ids'])}
    root=V3/'pretraining/E23i'
    trial=next(t for t in read(root/'summary.json')['trials'] if t['seed']==42)
    evidence=defaultdict(set)
    for fold in trial['folds']:
        i=fold['fold']
        p=root/'42'/f'fold{i}.pt'
        if hashlib.sha256(p.read_bytes()).hexdigest()!=fold['input_sha256']:raise ValueError(p)
        d=torch.load(p,map_location='cpu',weights_only=True)
        train=set()
        for h,g,frames in zip(d['sources'],d['clips'],d['frames'],strict=True):
            if g in d['validation_groups']:continue
            for n in frames:
                k=(h,int(n))
                evidence[k].add(i)
                train.add(k)
        if len(train)!=fold['train_frames']:raise ValueError((i,len(train)))
    mob=set()
    for w in lines(V3/'pretraining/mob/candidate_windows.jsonl'):
        for f in w['frames']:
            k=(w['sha256'],int(f))
            if k in mob or k in evidence:raise ValueError('duplicate SSL frame')
            mob.add(k)
    if len(mob)!=read(V3/'pretraining/mob/candidate_report.json')['unique_raw_frames']:
        raise ValueError('incomplete mob record')
    e23=len(evidence)
    for k in mob:evidence[k]=set()
    rows=[]
    for (h,n),folds in sorted(evidence.items()):
        v=videos.get(h)
        reason=('historical_frame' if (h,n) in old else 'missing_asset' if not v else 'historical_source' if h in tracks.values() else 'invalid_index' if not 0<=n<v['container_frames'] else 'candidate')
        rows.append(dict(sha256=h,frame=n,origin='MOBDrone' if (h,n) in mob else 'E23i',train_folds=sorted(folds),status=reason))
    from collections import Counter
    report=dict(experiment='E23i',seed=42,folds=len(trial['folds']),unique_training_frames=e23,mob_candidates=len(mob),combined_unique=len(rows),historical_frames=len(old),sources=len({h for h,n in evidence}),status=Counter(x['status'] for x in rows),approved_increment=0)
    (OUT/'ssl_frames.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    (OUT/'ssl.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':audit()
