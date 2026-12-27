"""Cross-batch upper bound for water-context candidates, never a training quota."""
from collections import Counter, defaultdict
import torch
from v3_extra_water import validate, cache_key, water
from v3_dvids_motion import O, read, sha
from v3_sources import dump


def capped(counts):
    # Integer ceiling on usable windows with any single source capped at 15%.
    for n in range(sum(counts),0,-1):
        if sum(min(c,n*15//100) for c in counts)>=n:
            return n
    return 0


def inventory():
    seen=set()
    sources=set()
    quality=Counter()
    by_view=defaultdict(Counter)
    trace=[]
    overlap=O/'acquisition/dvids_overlap/report.json'
    flags=set(read(overlap)['flagged_ids']) if overlap.exists() else set()
    batches={}
    for name in ('dvids_new','dvids_extra','rescue_next'):
        folder=O/'pretraining'/name
        p=folder/'report.json'
        batches[name]=sha(p)
        if name=='dvids_new':
            ctx=read(folder/'context.json')
            if ctx['source']!=sha(p) or ctx['teacher']!=water.REV or ctx['prompts']!=water.PROMPTS:
                raise ValueError('different screen')
        for item in read(p)['rows']:
            uid=item['uid']
            path=folder/(uid+'.pt')
            if uid in seen or item['sha256'] in sources or sha(path)!=item['digest']:
                raise ValueError('duplicate or changed recording')
            seen.add(uid)
            sources.add(item['sha256'])
            ws=sorted(torch.load(path,weights_only=True)['windows'],key=lambda w:w['frames'][0])
            if name=='dvids_new':
                rows=[r for r in ctx['rows'] if r['uid']==uid]
                evidence=folder/'context.json'
            else:
                evidence=(folder/'water' if name=='dvids_extra' else folder)/(uid+'.json')
                if not evidence.exists():
                    quality['pending']+=len(ws)
                    continue
                c=read(evidence)
                key={k:v for k,v in item.items() if k not in ('context_digest','counts')}
                if c['key']!=cache_key(key) or ('context_digest' in item and sha(evidence)!=item['context_digest']):
                    raise ValueError('stale screen')
                rows=c['rows']
            validate(rows,ws)
            for r,w in zip(rows,ws,strict=True):
                quality[r['context']]+=1
                if r['context']=='consistent_water' and uid not in flags:
                    by_view[w['view']][uid]+=1
            trace.append(dict(uid=uid,batch=name,windows=len(ws),source=item['sha256'],screen=sha(evidence)))
        if batches[name]!=sha(p):raise ValueError('batch changed while reading')
    views={k:dict(files=len(v),frames=16*sum(v.values()),upper_bound_after_file_cap=16*capped(list(v.values())),
                  largest_file_share=max(v.values())/sum(v.values())) for k,v in by_view.items()}
    report=dict(diagnostic_only=True,supervised=0,blind=0,formal_ssl=0,files=len(seen),windows=quality,
                unique_track_frames=16*sum(quality.values()),screened_files=len(trace),views=views,
                overlap_report=sha(overlap) if overlap.exists() else None,batches=batches,rows=trace,
                limitation='Per-file bound only. Box height proxy for view. Session and fold isolation unverified.')
    dump(O/'reports/water_inventory.json',report)
    print(quality,views)


if __name__=='__main__':inventory()
