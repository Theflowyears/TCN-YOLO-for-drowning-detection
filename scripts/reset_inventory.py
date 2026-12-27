"""Inventory local videos and flag exact plus sampled visual overlap. Never assigns labels."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,itertools,cv2,math,re
ROOT=Path(__file__).resolve().parents[1]
V3=ROOT/'outputs/experiments/dual_v3'
OUT=V3/'registry/reset_inventory'

def identify(p):
    before=p.stat()
    with p.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    cap=cv2.VideoCapture(str(p), cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    n=int(cap.get(7)); fps=cap.get(5)
    hashes=[]
    try:
        for k in (1,3,5,7,9):
            if n<=0 or not cap.set(1,n*k//10):continue
            ok,im=cap.read()
            if ok:
                g=cv2.cvtColor(cv2.resize(im,(9,8),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
                if g.std()>8:
                    hashes.append(format(int(''.join('1' if t else '0' for t in (g[:,1:]>g[:,:-1]).flat),2),'016x'))
    finally:cap.release()
    if p.stat().st_mtime_ns!=before.st_mtime_ns:raise ValueError(p)
    return dict(path=p.relative_to(ROOT).as_posix(),sha256=sha,bytes=before.st_size,container_frames=n,
                fps=fps if math.isfinite(fps) else None,screen_hashes=hashes,training_approved=False)

def compare(x,y):
    a,b=set(x),set(y)
    edges=[(i,j) for i in a for j in b if (int(i,16)^int(j,16)).bit_count()<=4]
    return any(i!=k and j!=l for (i,j),(k,l) in itertools.combinations(edges,2))

def build():
    OUT.mkdir(parents=True,exist_ok=True)
    old={x['sha']:x for x in map(json.loads,(V3/'registry/sources.jsonl').read_text(encoding='utf8').splitlines())}
    rows=[]
    for root in (ROOT/'data/external',V3/'acquisition'):
        for p in sorted(root.rglob('*')):
            if p.suffix.lower() not in {'.mp4','.avi','.mov','.webm','.mkv','.m4v'} or not p.is_file():continue
            row=identify(p)
            category=p.relative_to(root).parts[0]
            row['collection']=category
            row['historical']=row['sha256'] in old
            row['synthetic']=category.startswith('swimxyz')
            row['dvids']=p.stem if p.stem.isdigit() and ('dvids' in category or category.startswith('rescue_') and p.with_suffix('.json').exists()) else None
            rows.append(row)
            if len(rows)%50==0:print(len(rows),flush=True)
    unique={x['sha256']:x for x in rows}
    pairs=[]
    for x,y in itertools.combinations(rows,2):
        reason=('same_bytes' if x['sha256']==y['sha256'] else 'publisher_id' if x['dvids'] and x['dvids']==y['dvids'] else 'visual_review' if compare(x['screen_hashes'],y['screen_hashes']) else None)
        if reason:pairs.append(dict(a=x['path'],b=y['path'],reason=reason))
    for label,data in [('assets',rows),('overlap',pairs)]:
        (OUT/(label+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in data),encoding='utf8')
    summary=dict(total=len(rows),unique=len(unique),copies=len(rows)-len(unique),historical=len(set(old)&unique.keys()),
                 collections=Counter(x['collection'] for x in rows),synthetic_unique=sum(x['synthetic'] for x in unique.values()),
                 insufficient_samples=sum(len(set(x['screen_hashes']))<2 for x in rows),pairs=Counter(x['reason'] for x in pairs),
                 approved_increment=0)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':build()
