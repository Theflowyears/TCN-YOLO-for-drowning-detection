"""Reconcile overlapping observations without bridging missing or contested frames."""
from collections import Counter,defaultdict
import json
from reset_collision import read_rows,ROOT

def main():
    reg=ROOT/'registry'
    runs=defaultdict(list)
    for source in ['reset_fragments','reset_collision']:
        for w in read_rows(reg/source/'windows.jsonl'):
            for part in w['parts']:
                tid,={x['id'] for x in part}
                runs[w['source'],w['track'],tid].append((w['window'],part))
    rows=[]
    seen=set()
    for (h,t,i),parts in sorted(runs.items()):
        by_frame={}
        edges={}
        origins=defaultdict(set)
        for wid,part in parts:
            for obs in part:
                f=obs['frame']
                if by_frame.setdefault(f,obs)!=obs:raise ValueError('two boxes for same person')
                origins[f].add(wid)
                seen.add((h,f))
            for a,b in zip(part,part[1:]):
                f,n=a['frame'],b['frame']
                if f>=n or edges.setdefault(f,n)!=n:raise ValueError('conflicting order')
        ordered=sorted(by_frame)
        seq=[]
        for k,f in enumerate(ordered):
            seq.append(by_frame[f])
            if f in edges:
                if edges[f]!=ordered[k+1]:raise ValueError('overlapping clocks')
                continue
            rows.append(dict(source=h,track=t,detection_id=i,observations=seq,
                             windows=sorted(set.union(*(origins[x['frame']] for x in seq))),
                             approved=False,role=None))
            seq=[]
    if len(seen)!=json.loads((reg/'reset_collision/summary.json').read_text())['combined_candidate_frames']:raise ValueError('incomplete')
    report=dict(unique_frames=len(seen),chains=len(rows),lengths=Counter(len(r['observations']) for r in rows),
                at_least_16=sum(len(r['observations'])>=16 for r in rows),approved=0)
    out=reg/'reset_collision'
    (out/'chains.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (out/'chain_summary.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()
