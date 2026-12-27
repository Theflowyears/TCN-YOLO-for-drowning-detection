"""Intersect the ninth intake's actual track observations with shot and domain holds."""
from reset_semantic_candidates import ROOT,read
from collections import Counter
import json
def audit():
    reg=ROOT/'registry'
    base=reg/'anchored_role9'
    meta={m['uid']:m for m in read(ROOT/'acquisition/role9/manifest.json') if m['status']=='pending_review'}
    raw=list(map(json.loads,(base/'windows.jsonl').read_text().splitlines()))
    competitors=list(map(json.loads,(base/'competition.jsonl').read_text().splitlines()))
    if sorted(r['window'] for r in competitors)!=list(range(len(raw))):raise ValueError('coverage')
    rows=[]
    for c in competitors:
        r=raw[c['window']]
        uid=c['uid']
        m=meta[uid]
        shots=read(reg/'role9_shots'/(uid+'.json'))
        if not c['source']==r['source']==shots['source']==m['sha256'] or m['blind']:raise ValueError(uid)
        frames=[x['frame'] for x in r['observations']]
        if frames!=[x['frame'] for x in c['observations']]:raise ValueError('frame mismatch')
        hold=c['issues'][:]
        if any(frames[0]<f<=frames[-1] for f in shots['cuts']):hold.append('transition')
        if uid=='196544206':hold.append('underwater_only')
        if uid=='84967003':hold.append('orientation_review')
        rows.append(dict(window=c['window'],uid=uid,source=r['source'],frames=frames,group_proxy=m['creator_group'],
                         dual_support=sum(r['paired_mask']),hold=hold,role=None,approved=False))
    summary=dict(windows=len(rows),holds=Counter(k for r in rows for k in r['hold']),
                 review_by_source=Counter(r['uid'] for r in rows if not r['hold']),
                 review_groups=len({r['group_proxy'] for r in rows if not r['hold']}),approved=0)
    (base/'shot_audit.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2))
    print(summary)
if __name__=='__main__':audit()
