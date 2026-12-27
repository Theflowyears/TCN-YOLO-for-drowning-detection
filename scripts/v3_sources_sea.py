"""Acquire train-only SeaDronesSee candidates with explicit image and annotation digests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from io import BytesIO
import hashlib
import json

import shutil
import time

import requests
from threading import local
thread_state=local()
from PIL import Image
from v3_sources import OUT,ROOT,RESERVE,HEAD,now,dump,digest

REPO='dronefreak/SeaDronesSee'
REV='234db521d5be5f2509f55bf67a1200885f4cb103'
BASE=f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/'


def get(url,deadline=None):
    if not hasattr(thread_state,'client'):
        thread_state.client=requests.Session()
    for i in range(4):
        if i and deadline is not None and time.monotonic()>=deadline:
            raise TimeoutError("queue deadline")
        try:
            with thread_state.client.get(url,headers=HEAD,timeout=(8,25),stream=True) as r:
                r.raise_for_status()
                body=bytearray()
                for chunk in r.iter_content(131072):
                    body.extend(chunk)
                    if len(body)>8<<20:
                        raise ValueError('size')
                return bytes(body)
        except requests.RequestException as exc:
            if i==3 or getattr(exc.response,'status_code',0) in (403,404,429):
                raise
            time.sleep(2**i)


def parse(raw):
    boxes=[]
    for line in raw.decode().splitlines():
        if not line.strip():
            continue
        c,*v=line.split()
        if c not in ('0','1','2','3','4') or len(v)!=4:
            raise ValueError('format')
        b=list(map(float,v))
        if any(not 0<=x<=1 for x in b) or min(b[2:])<=0:
            raise ValueError('geometry')
        boxes.append([int(c),*b])
    return boxes


def acquire(count=256,seconds=900):
    deadline=time.monotonic()+seconds
    dest=OUT/'sea'
    dest.mkdir(parents=True,exist_ok=True)
    info=json.loads(get(f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}'))
    if info['sha']!=REV or info['cardData']['license']!='cc0-1.0':
        raise ValueError('mirror metadata changed')
    files=set(f['rfilename'] for f in info['siblings'])
    roots=[ROOT.parent/'video/seadronessee/data/images',ROOT/'data/external/rescue_v2_candidates/seadronessee']
    known={p.stem for d in roots for p in d.rglob('*.jpg')}
    pairs=[]
    for f in sorted(files):
        label=f.replace('/images/','/labels/').replace('.jpg','.txt')
        if f.startswith('data/images/train/') and f.endswith('.jpg') and label in files and Path(f).stem.isdigit() and Path(f).stem not in known:
            pairs.append((f,label))
    if not pairs:
        raise ValueError('no new images')
    spec=get(BASE+'data/data.yaml')
    if b'0: swimmer' not in spec:
        raise ValueError('class mapping')
    (dest/'mapping.yaml').write_bytes(spec)
    (dest/'README.upstream.md').write_bytes(get(BASE+'README.md'))
    dump(dest/'available.json',dict(repo=REPO,revision=REV,license='cc0-1.0 per mirror',checked=now(),pairs=pairs))
    print(len(pairs),'available',flush=True)
    metadata={}
    for shard in range(3):
        m=dest/f'metadata{shard}.jsonl'
        if not m.exists():
            m.write_bytes(get(BASE+f'data/images/train/shard_{shard:03}/metadata.jsonl'))
        for line in m.read_text(encoding='utf8').splitlines():
            d=json.loads(line)
            metadata[d['file_name']]={k:d.get(k) for k in ('frame_no','source','drone','altitude_m','gimbal_pitch_deg')}
    def one(pair):
        f,ann=pair
        p=dest/Path(f).name
        meta=p.with_suffix('.json')
        try:
            if meta.exists():
                row=json.loads(meta.read_text(encoding='utf8'))
                if digest(p)!=row['sha256'] or digest(p.with_suffix('.txt'))!=row['label_sha256']:
                    raise ValueError('local digest')
                return dict(row,flight=metadata.get(p.name))
            if time.monotonic()>=deadline:
                return dict(status='queued',file=f)
            if shutil.disk_usage(dest).free<RESERVE+(100<<20):
                raise ValueError('disk')
            raw=get(BASE+ann,deadline)
            boxes=parse(raw)
            img=get(BASE+f,deadline)
            with Image.open(BytesIO(img)) as im:
                wh=im.size
                im.verify()
            for path,buf in [(p,img),(p.with_suffix('.txt'),raw)]:
                if path.exists() and path.read_bytes()!=buf:
                    raise ValueError('local conflict')
                path.write_bytes(buf)
            row=dict(path=p.relative_to(ROOT).as_posix(),url=BASE+f,label_url=BASE+ann,
                     acquired=now(),sha256=digest(p),label_sha256=digest(p.with_suffix('.txt')),
                     version=REV,flight=metadata.get(p.name),status='pending_review',approved=False,blind=False,
                     bytes=len(img),size=wh,boxes=boxes,swimmers=sum(x[0]==0 for x in boxes),
                     publisher_split='train',license='cc0-1.0 per mirror, verify upstream')
            dump(meta,row)
            return row
        except (OSError,ValueError) as exc:
            return dict(status='blocked',file=f,error=str(exc)[:140])
    # Spread across the sorted catalogue. No adjacency or identity inferred.
    chosen=[pairs[i*len(pairs)//min(count,len(pairs))] for i in range(min(count,len(pairs)))]
    with ThreadPoolExecutor(8) as pool:
        with (dest/'manifest.incomplete').open('w',encoding='utf8') as out:
            for i,row in enumerate(pool.map(one,chosen)):
                print(json.dumps(row),file=out,flush=True)
                if i%100==0 and row['status']!='queued':
                    print(i,row['status'],flush=True)
    (dest/'manifest.incomplete').replace(dest/'manifest.jsonl')
    audit()


def audit():
    folder=OUT/'sea'
    rows=[json.loads(l) for l in (folder/'manifest.jsonl').read_text().splitlines()]
    valid={}
    for r in rows:
        if r['status']=='pending_review':
            path=ROOT/r['path']
            if digest(path)!=r['sha256'] or digest(path.with_suffix('.txt'))!=r['label_sha256']:
                raise ValueError('changed files')
            valid[r['sha256']]=r
    sizes={r['bytes'] for r in valid.values()}
    overlap=set()
    for base in [ROOT.parent/'video/seadronessee/data/images',ROOT/'data/external/rescue_v2_candidates/seadronessee']:
        for p in base.rglob('*.jpg'):
            if p.stat().st_size in sizes:
                overlap.add(digest(p))
    prior=set(valid)&overlap
    for h in prior:
        valid.pop(h)
    result=dict(queued=sum(r['status']=='queued' for r in rows),unique=len(valid),requested=len(rows),failed=sum(r['status']=='blocked' for r in rows),
                matched_prior=len(prior),swimmers=sum(r['swimmers'] for r in valid.values()),
                swimmer_images=sum(r['swimmers']>0 for r in valid.values()),
                bytes=sum(r['bytes'] for r in valid.values()),approved=0,blind=0)
    dump(folder/'report.json',result)
    print(result)


if __name__=='__main__':
    acquire()
