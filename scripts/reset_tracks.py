"""Find conservative dual-detector tracklets for further role review only."""
from reset_batches import batch_files
import json,hashlib
from pathlib import Path
import sys
from reset_fragments import ROOT
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from drone_rescue.tracking.geometry import iou

def chains(record):
    live=[]
    for f,pairs in record['pairs'].items():
        now=[]
        for i,j in pairs:
            now.append((int(f),record['teacher'][f][i],record['detector'][f][j]))
        links=[(i,j) for i,c in enumerate(live) for j,n in enumerate(now)
               if min(iou(c[-1][1],n[1]),iou(c[-1][2],n[2]))>=.30]
        matches={j:i for i,j in links if sum(a==i or b==j for a,b in links)==1}
        for i,c in enumerate(live):
            if i not in matches.values():yield c
        live=[live[matches[j]]+[n] if j in matches else [n] for j,n in enumerate(now)]
    yield from live

def main():
    out=ROOT/'annotation/reset_tracks'
    out.mkdir(exist_ok=True)
    report={}
    for p in sorted((ROOT/'annotation/reset_people').glob('*.json')):
        raw=p.read_bytes()
        data=json.loads(raw)
        h=data['stats']['source_sha256']
        meta,=[json.loads(x.read_text()) for x in batch_files((ROOT/'acquisition'),''+p.name)]
        if meta['sha256']!=h or meta['status']!='pending_review' or meta['blind']!=0:raise ValueError(p)
        if list(data['pairs'])!=[str(round(i*meta['fps']/10)) for i in range(int(meta['seconds']*10))]:raise ValueError(p)
        runs=[x for x in chains(data) if len(x)>=16]
        summary=dict(segments=len(runs),max_length=max(map(len,runs),default=0),unique_frames=len({f for x in runs for f,_,_ in x}),approved=0)
        report[p.stem]=summary
        (out/p.name).write_text(json.dumps(dict(source=h,review_sha256=hashlib.sha256(raw).hexdigest(),summary=summary,segments=runs,role=None,training=False)))
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()

