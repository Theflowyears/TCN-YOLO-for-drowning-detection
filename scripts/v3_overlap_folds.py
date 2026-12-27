"""Check sampled overlap candidates against actual SSL frames in each frozen fold."""
from collections import defaultdict
import json
from pathlib import Path
import torch
from run_v3 import O,read,sha
from v3_sources import dump

REPORT=O/'acquisition/dvids_overlap/report.json'


def intervals(records, matches):
    # Expand every alignment into all matching seconds, not just the first run.
    flagged=defaultdict(set)
    for r in matches:
        a,b=r['uid'],r['other']
        offset=r['other_start']-r['start']
        hits={t for t,h in records[a].items() if t+offset in records[b] and
              (h^records[b][t+offset]).bit_count()<=4}
        if len(hits)!=r['matching_seconds']:
            raise ValueError('stale overlap')
        for t in hits:
            flagged[a].update((t-1,t,t+1))
            flagged[b].update((t+offset-1,t+offset,t+offset+1))
    return flagged


def audit():
    report=read(REPORT)
    ids=report['flagged_ids']
    lookup={}
    records={}
    for uid in ids:
        info=report['rows'][uid]
        h=info['sha256']
        path=REPORT.parent/(h+'.json')
        if sha(path)!=info['checksum']:raise ValueError('fingerprint changed')
        records[uid]=dict(read(path)['frames'])
        lookup[h]=uid
    flags=intervals(records,report['matches'])
    fps={r['sha']:r['fps'] for r in map(json.loads,(O/'registry/sources.jsonl').read_text().splitlines())}
    for name in ('dvids','dvids_extra','rescue_next','rescue_next/recent'):
        for r in read(O/'acquisition'/name/'manifest.json'):
            if r['status']=='pending_review':fps[r['sha256']]=r['fps']
    trials=[]
    for exp in ('E23b','E23c','E23d','E23e'):
        for seed in (42,123,2026):
            folder=O/'pretraining'/exp/str(seed)
            meta=read(folder/'report.json')
            if sorted(t['fold'] for t in meta['folds'])!=list(range(5)):raise ValueError('incomplete folds')
            for row in meta['folds']:
                p=folder/f"fold{row['fold']}.pt"
                if sha(p)!=row['input_sha256'] or sha(p.with_suffix('.pth'))!=row['checksum']:
                    raise ValueError('frozen data changed')
                d=torch.load(p,weights_only=True)
                hits=defaultdict(list)
                roles={}
                for h,g,frames in zip(d['sources'],d['clips'],d['frames'],strict=True):
                    if h not in lookup:continue
                    uid=lookup[h]
                    role='validation' if g in d['validation_groups'] else 'train'
                    if roles.setdefault(uid,role)!=role:raise ValueError('duplicate source')
                    used=[f for f in frames if round(f/fps[h]) in flags[uid]]
                    if used:hits[uid].extend(used)
                cross=[(a,b) for a,b in {tuple(sorted((r['uid'],r['other']))) for r in report['matches']}
                       if a in roles and b in roles and roles[a]!=roles[b]]
                trials.append(dict(experiment=exp,seed=seed,fold=row['fold'],roles=roles,used=hits,
                                   opposite_sides=sorted(cross),input_sha256=row['input_sha256']))
    summary=dict(diagnostic_only=True,source=sha(REPORT),trials=len(trials),
                 flagged_folds=sum(bool(t['opposite_sides']) for t in trials),
                 touched_folds=sum(bool(t['used']) for t in trials),
                 touched_ids=sorted({k for t in trials for k in t['used']}),
                 both_sides=sum(any(a in t['used'] and b in t['used'] for a,b in t['opposite_sides']) for t in trials))
    print(summary)
    dump(O/'reports/overlap_folds.json',dict(**summary,rows=trials))


if __name__=='__main__':audit()
