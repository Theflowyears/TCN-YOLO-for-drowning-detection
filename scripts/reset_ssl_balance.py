"""Candidate-only feasibility audit. Capture days remain proxies, not verified sessions."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib,json
from reset_fragments import ROOT

def folds(sizes):
    if not sizes or min(sizes.values())<=0:raise ValueError('invalid group sizes')
    buckets=[[] for _ in range(5)]
    for day in sorted(sizes,key=lambda k:(-sizes[k],k)):
        min(buckets,key=lambda b:sum(sizes[k] for k in b)).append(day)
    results=[]
    for held in buckets:
        train=sorted(set(sizes)-set(held))
        n=sum(sizes[d] for d in train)
        share=max((sizes[d]/n for d in train),default=1)
        results.append(dict(held=sorted(held),train=train,train_frames=n,max_fraction=share,
                            proxy_pass=bool(held and len(train)>=7 and share<=.15)))
    return results

def audit():
    reg=ROOT/'registry'
    src=reg/'reset_inventory/ssl_sources.jsonl'
    def rows(p):return list(map(json.loads,p.read_text(encoding='utf8').splitlines()))
    assets={x['path']:x for x in rows(reg/'reset_overlap/assets.jsonl')}
    withheld={assets[x[k]]['sha256'] for x in rows(reg/'reset_overlap/pairs.jsonl') for k in ('a','b')}
    for name in ('reset_collect2','reset_collect3','reset_public'):
        path=ROOT/'acquisition'/name/'report.json'
        if path.exists():
            for r in json.loads(path.read_text()).get('matches',[]):withheld.update([r['uid'],r['other']])
    old={x['sha'] for x in rows(reg/'sources.jsonl')}
    seen=set()
    days=defaultdict(list)
    held=Counter()
    for row in rows(src):
        h=row['sha256']
        raw=(ROOT.parents[2]/row['evidence']).read_bytes()
        meta=json.loads(raw)
        if hashlib.sha256(raw).hexdigest()!=row['evidence_hash'] or meta['sha256']!=h or assets[meta['path']]['sha256']!=h:
            raise ValueError('evidence mismatch')
        frames=row['frames']
        for f in frames:
            if (h,f) in seen or not 0<=f<meta['frames']:raise ValueError('duplicate or invalid frame')
            seen.add((h,f))
        if h in old or h in withheld or row['status']!='ssl_candidate' or len(set(assets[meta['path']]['screen_hashes']))<2:
            held[h]=len(frames)
            continue
        days[row['day']].append(dict(source=h,frames=len(frames)))
    sizes={d:sum(t['frames'] for t in ts) for d,ts in days.items()}
    parts=folds(sizes)
    report=dict(approved=0,training=False,proxy_only=True,sources=sum(map(len,days.values())),days=len(days),
                unique_candidate_frames=sum(sizes.values()),hold_frames=sum(held.values()),
                max_fraction_by_fold=[x['max_fraction'] for x in parts],proxy_balance=all(x['proxy_pass'] for x in parts))
    out=reg/'reset_ssl_balance'
    out.mkdir(exist_ok=True)
    (out/'candidate_days.json').write_text(json.dumps(dict(groups=days,folds=parts,hold=held),indent=2))
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':audit()
