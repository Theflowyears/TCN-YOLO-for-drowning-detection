"""Review local acquisition candidates with two frozen detectors, never infer behavior labels."""
from reset_batches import batch_files
import hashlib
import inspect
import json
import math
import tempfile
from pathlib import Path
from v3_concurrent_person import MODEL, REVIEW, review, sha, iou, ROOT


def matches(a,b):
    links=[(i,j) for i,x in enumerate(a) for j,y in enumerate(b) if iou(x,y)>=.30]
    return [(i,j) for i,j in links if sum(k==i or l==j for k,l in links)==1]


def result(a,b,targets,source,weights):
    keys = [str(i) for i in sorted(targets)]
    if not keys or list(a) != keys or list(b) != keys:
        raise ValueError('missing or misplaced frames')
    for boxes in (*a.values(), *b.values()):
        if not isinstance(boxes,list):
            raise ValueError('invalid box collection')
        for box in boxes:
            x,y,u,v = box
            if not (0 <= x < u <= 1 and 0 <= y < v <= 1):
                raise ValueError('invalid normalized coordinates')
    hits={f:[list(pair) for pair in matches(a[f],b[f])] for f in a}
    stats=dict(source_sha256=source,weights=weights,samples=len(a),
               teacher_frames=sum(map(bool,a.values())),motion_detector_frames=sum(map(bool,b.values())),
               unambiguous_pair_frames=sum(map(bool,hits.values())),role=None,approved=0)
    return dict(stats=stats,teacher=a,detector=b,pairs=hits)


def save(path,data):
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf8') as tmp:
        json.dump(data,tmp,allow_nan=False)
    Path(tmp.name).replace(path)


def cached(path,targets,source,weights,key):
    if not path.exists():
        return False
    try:
        old=json.loads(path.read_text(encoding='utf8'))
        return (old.pop('key',None)==key and
                old==result(old['teacher'],old['detector'],targets,source,weights))
    except (ValueError,KeyError,TypeError,AttributeError):
        return False


def inventory(folder, root):
    videos=sorted(batch_files(folder,'*.mp4'))
    if not videos or len({p.stem for p in videos})!=len(videos):
        raise ValueError('missing input or conflicting IDs')
    authorized={}
    for manifest in batch_files(folder,'manifest.json'):
        rows=json.loads(manifest.read_text(encoding='utf-8-sig'))
        for row in rows:
            if row.get('status')!='pending_review':
                continue
            path=root/row['path']
            if path.parent!=manifest.parent or path in authorized:
                raise ValueError('conflicting or misplaced acquisition record')
            authorized[path]=row
    if set(videos)!=set(authorized):
        raise ValueError('acquisition files and pending entries disagree')
    for p in videos:
        if json.loads(p.with_suffix('.json').read_text(encoding='utf-8-sig'))!=authorized[p]:
            raise ValueError('source metadata mismatch')
    return [(p,authorized[p]) for p in videos]


def run(check_only=False):
    base=ROOT/'outputs/experiments/dual_v3'
    out=base/'annotation/reset_people'
    out.mkdir(exist_ok=True,parents=True)
    spec=json.loads((ROOT/'configs/dual_v3.json').read_text())['motion']['detector']
    models=[(MODEL,REVIEW),(ROOT/spec['path'],spec['sha256'])]
    if any(sha(p)!=h for p,h in models):raise ValueError('changed weights')
    weights=[h for p,h in models]
    detectors=[]
    stale=[]
    for p,r in inventory(base/'acquisition',ROOT):
        if (sha(p)!=r['sha256'] or r['status']!='pending_review' or r.get('rights') is not True
            or r.get('blind')!=0 or r['path']!=p.relative_to(ROOT).as_posix()
            or not 10<=r['fps']<=120 or not math.isclose(r['frames']/r['fps'],r['seconds'])):
            raise ValueError(p)
        targets={round(i*r['fps']/10) for i in range(int(10*r['seconds']))}
        dest=out/(p.stem+'.json')
        key=hashlib.sha256(('10Hz'+inspect.getsource(review)+inspect.getsource(matches)+inspect.getsource(iou)).encode()).hexdigest()
        if cached(dest,targets,r['sha256'],weights,key):
            print(p.stem,'verified cache',flush=True)
            continue
        if check_only:
            stale.append(p.stem)
            continue
        if not detectors:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(2)
            detectors=[YOLO(str(path)) for path,h in models]
        a,b=[review(p,targets,det) for det in detectors]
        data=result(a,b,targets,r['sha256'],weights)
        if sha(p)!=r['sha256']:
            raise ValueError('source changed during screening')
        save(dest,dict(data,key=key))
        print(p.stem,data['stats'],flush=True)


    if stale:
        raise SystemExit('Missing or invalid screening: ' + ', '.join(stale))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Validate existing screens; do not start inference.')
    run(parser.parse_args().check_only)
