"""Separate evidence for candidate SSL and training quotas. Never assigns roles or opens blind labels."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from reset_inventory import V3,ROOT,OUT
from reset_ssl import read,lines
sys.path.insert(0,str(ROOT))
from v3_split import protected,canonical

def main():
    assets=lines(OUT/'source_hashes.jsonl')
    paths=defaultdict(list)
    for a in assets:paths[a['sha256']].append(a['path'])
    (OUT/'duplicate_paths.json').write_text(json.dumps([p for p in paths.values() if len(p)>1],indent=2))
    groups,hashes,ids=protected()
    flags=set(read(V3/'acquisition/dvids_overlap/report.json')['flagged_ids'])
    days=Counter()
    candidates=defaultdict(list)
    for w in lines(OUT/'ssl_frames.jsonl'):
        if w['origin']=='E23i' and w['status']=='candidate':candidates[w['sha256']].append(w['frame'])
    records=[]
    for h,frames in sorted(candidates.items()):
        p=ROOT/paths[h][0]
        side=p.with_suffix('.json')
        r=read(side)
        uid=p.stem
        if h!=r['sha256'] or not r['rights'] or uid!=r['url'].split('/')[4] or max(frames)>=r['frames']:raise ValueError(p)
        from datetime import datetime
        day=(datetime.strptime(r['taken'],'%m.%d.%Y') if r.get('taken') else datetime.strptime(r['virin'][:6],'%y%m%d')).date().isoformat()
        restricted=h in hashes or uid in ids or canonical('dvids:'+uid) in groups or uid in flags
        if not restricted:days[day]+=len(frames)
        records.append(dict(sha256=h,source=r['url'],day=day,license=r['license'],evidence=str(side.relative_to(ROOT)),evidence_hash=hashlib.sha256(side.read_bytes()).hexdigest(),frames=sorted(frames),status='hold' if restricted else 'ssl_candidate',approved=False))
    (OUT/'ssl_sources.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records))
    summary=dict(assets=len(assets),unique=len(paths),duplicate_groups=sum(len(x)>1 for x in paths.values()),dvids_candidate_frames=sum(days.values()),dates=len(days),dates_not_sessions=True,largest_day=max(days.values(),default=0),quota_approved=0,training_ready=False)
    (OUT/'screen.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':main()
