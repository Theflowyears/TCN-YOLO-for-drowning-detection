"""Audit the frozen swimmer export without loading a model or validation labels."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import math
import re
from io import BytesIO
from itertools import combinations
from PIL import Image
import zipfile
import yaml
from v3_swimmer_masks import REF,OUT

PIN='ac9d28e28d0c3923597fb71f6029f78dfc4782cf48c4e73d69c6e1c565b68ef0'


def polygon(line):
    c,*raw=line.split()
    if c not in ('0','1') or len(raw)<6 or len(raw)%2:
        raise ValueError('invalid segmentation')
    points=list(zip(*[iter(map(float,raw))]*2))
    if any(not (0<=x<=1 and 0<=y<=1) for x,y in points):
        raise ValueError('outside image')
    area=math.fsum(x*v-u*y for (x,y),(u,v) in zip(points,points[1:]+points[:1]))
    if not area:
        raise ValueError('degenerate polygon')
    return c


def inventory(z):
    names=z.namelist()
    files=set(names)
    if len(names)!=len(files):
        raise ValueError('duplicate zip member')
    origins=defaultdict(set)
    digests=defaultdict(set)
    pixels=defaultdict(set)
    series=defaultdict(Counter)
    thumbnails=defaultdict(list)
    counts=Counter()
    rows=[]
    for name in sorted(files):
        if not name.endswith('.jpg'):
            continue
        split,folder,filename=name.split('/')
        if split not in ('train','valid') or folder!='images':
            raise ValueError('unrecognized split')
        origin=filename.split('.rf.')[0].casefold()
        encoded=z.read(name)
        h=hashlib.sha256(encoded).hexdigest()
        with Image.open(BytesIO(encoded)) as image:
            if image.size!=(640,640):
                raise ValueError('unexpected resolution')
            rgb=image.convert('RGB')
            decoded=hashlib.sha256(rgb.tobytes()).hexdigest()
            if split=='train':
                thumbnails[origin].append(rgb.resize((32,32),Image.Resampling.BOX).tobytes())
        pixels[decoded].add(split)
        prefix=re.sub(r'[-_]\d+(_png)?_jpg$','',origin)
        series[prefix][split]+=1
        origins[origin].add(split)
        digests[h].add(split)
        counts[split]+=1
        if split!='train':
            continue
        label='train/labels/'+Path(filename).stem+'.txt'
        classes=Counter()
        error=None
        if label not in files:
            error='missing'
        else:
            try:
                classes.update(polygon(s) for s in z.read(label).decode('utf-8-sig').splitlines() if s.strip())
                if not classes:
                    error='empty'
            except ValueError:
                error='invalid'
        counts[error or 'nonempty_valid_geometry']+=1
        if not error:
            counts.update({'class_'+c:n for c,n in classes.items()})
        rows.append(dict(path=name,origin=origin,prefix=prefix,sha256=h,pixel_sha256=decoded,error=error,classes=classes))
    for r in rows:
        r['cross_split']=len(origins[r['origin']])>1 or len(pixels[r['pixel_sha256']])>1
        r['shared_video_prefix']=r['prefix'].endswith('_mp4') and len(series[r['prefix']])>1
    # Weak diagnostic for re-encoding, never used to release a sample.
    near={}
    for key,images in thumbnails.items():
        if len(images)>1:
            near[key]=sum(sum(abs(x-y) for x,y in zip(a,b))<=2*len(a)
                          for a,b in combinations(images,2))
    return dict(counts=counts,train_unique_bytes=sum('train' in s for s in digests.values()),
                train_unique_pixels=sum('train' in s for s in pixels.values()),
                overlapping_pixels=sum(len(s)>1 for s in pixels.values()),
                possible_video_overlap=sum(r['shared_video_prefix'] for r in rows),
                shared_prefixes={k:v for k,v in series.items() if len(v)>1},
                repeated_origins=len(near),similar_origins=sum(n>0 for n in near.values()),
                similar_pairs=sum(near.values()),
                train_unique_origins=sum('train' in s for s in origins.values()),
                overlapping_hashes=sum(len(s)>1 for s in digests.values()),
                overlapping_names=sum(len(s)>1 for s in origins.values()),
                train_rows_with_overlap=sum(r['cross_split'] for r in rows),rows=rows)


def main():
    p=OUT/REF.replace('/','_')/'v1.zip'
    meta=json.loads(p.with_suffix('.json').read_text())
    with p.open('rb') as f:
        if (hashlib.file_digest(f,'sha256').hexdigest()!=PIN or meta['sha256']!=PIN
            or meta['ref']!=REF or meta['version']!=1 or meta['bytes']!=p.stat().st_size):
            raise ValueError('changed mask export')
    with zipfile.ZipFile(p) as z:
        config=yaml.safe_load(z.read('data.yaml'))
        report=inventory(z)
    report.update(archive=PIN,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  license_hint=meta['license_hint'],embedded=config['roboflow'],
                  names=config['names'],status='quarantine',approved_frames=0,blind=0,
                  blockers=['license conflict','unresolved numeric class semantics','no actor/session or event timeline'])
    target=OUT/'audit.json'
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2),encoding='utf8')
    tmp.replace(target)
    print({k:v for k,v in report.items() if k!='rows'})


if __name__=='__main__':
    main()
