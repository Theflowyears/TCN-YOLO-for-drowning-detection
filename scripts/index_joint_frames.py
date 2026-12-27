"""Index annotated, decoded source frames and materialize a reproducible extra YOLO subset."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.historical_holdouts import protection, sha

DATA=ROOT/'data/external/mobdrone_video_expanded'


def decode(member,frames,boxes,known,out):
    name=Path(member['member']).stem
    src=DATA/(name+'.mp4')
    if not name.startswith('DJI_0915_') or sha(src)!=member['sha256']:
        raise ValueError(name)
    cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    saved=0
    rows=[]
    try:
        for n in range(len(frames)):
            if not cap.grab():
                raise ValueError((name,n))
            if (name,n) in known or n%5==4:
                continue
            w,h,key=frames[n]
            ok,im=cap.retrieve()
            if not ok or im.shape[:2]!=(h,w):
                raise ValueError((name,n,'decode'))
            labels=[]
            for x,y,bw,bh in boxes[key]:
                l,t,r,b=max(0,x/w),max(0,y/h),min(1,(x+bw)/w),min(1,(y+bh)/h)
                if r>l and b>t:
                    labels.append([(l+r)/2,(t+b)/2,r-l,b-t])
            row=dict(clip=name,source_sha256=member['sha256'],frame=n,source=str(src),boxes=labels,
                     split='train',reviewed=False,frame_hash=hashlib.blake2b(memoryview(im),digest_size=16).hexdigest())
            if n%10 in (2,7):
                if shutil.disk_usage(out).free<30<<30:
                    raise OSError('storage reserve')
                filename=f'{name}_{n:06d}'
                dst=out/'images'/(filename+'.jpg')
                # Preserve the raw reference; use a smaller training copy for throughput.
                if w>1536:
                    im=cv2.resize(im,(1536,round(h*1536/w)),interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(dst),im,[cv2.IMWRITE_JPEG_QUALITY,91]):
                    raise OSError(dst)
                (out/'labels'/(filename+'.txt')).write_text(''.join('0 '+' '.join(map(str,b))+'\n' for b in labels))
                row.update(path=dst.resolve().as_posix(),sha256=sha(dst))
                saved+=1
            rows.append(row)
    finally:
        cap.release()
    print(name,len(rows),saved,flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('index','out','prior'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    out=args.out
    cv2.setNumThreads(1)
    catalog=json.loads((DATA/'source.json').read_text())
    members=catalog['members']
    registry=[dict(path=m['member'],sha256=m['sha256'],group='mobdrone:official_training') for m in members]
    held=protection(ROOT/'outputs/joint',registry)
    if held['excluded'] or held['missing']:
        raise ValueError(held['excluded'])
    ann=DATA/'annotations_person_coco_classes.json'
    with ann.open('rb') as f:
        if 'md5:'+hashlib.file_digest(f,'md5').hexdigest()!=catalog['annotation_md5']:
            raise ValueError('annotation digest')
        f.seek(0)
        coco=json.load(f)
    person=next(c['id'] for c in coco['categories'] if c['name']=='person')
    boxes=defaultdict(list)
    crowd=set()
    for a in coco['annotations']:
        if a['category_id']==person:
            if a.get('iscrowd'):
                crowd.add(a['image_id'])
            else:
                boxes[a['image_id']].append(a['bbox'])
    frames=defaultdict(dict)
    for r in coco['images']:
        clip,num=Path(r['file_name']).stem.rsplit('_',1)
        frames[clip.replace('0007_40m','0007_40')][int(num)]=(r['width'],r['height'],r['id'])
    del coco
    old=[json.loads(s) for s in (args.index/'sources.jsonl').read_text().splitlines()]
    known={(r['source'],r['source_index']) for r in old}
    known.update((name,n) for name,data in frames.items() for n,(_,_,key) in data.items() if key in crowd)
    out.mkdir(parents=True,exist_ok=False)
    for k in ('images','labels'):
        (out/k).mkdir()
    seen=set()
    paths=[]
    encoded={r['sha256'] for r in old}
    for split in ('val_clean','test_clean'):
        for f in (ROOT/'outputs/joint/person_clean_mirror/images'/split).glob('*.jpg'):
            encoded.add(sha(f))
    with ThreadPoolExecutor(2) as pool,(out/'frames.jsonl').open('w') as f:
        for chunk in pool.map(lambda m:decode(m,frames[Path(m['member']).stem],boxes,known,out),members):
            for row in chunk:
                if row['frame_hash'] in seen or row.get('sha256') in encoded:
                    continue
                seen.add(row['frame_hash'])
                if 'path' in row:
                    paths.append(row['path'])
                    encoded.add(row['sha256'])
                print(json.dumps(row),file=f)
    train=(args.prior/'train.txt').read_text().splitlines()+paths
    random.Random(42).shuffle(train)
    (out/'train.txt').write_text(''.join(x+'\n' for x in train))
    spec=yaml.safe_load((args.prior/'data.yaml').read_text())
    spec.update(train=(out/'train.txt').resolve().as_posix(),path=out.resolve().as_posix())
    (out/'data.yaml').write_text(yaml.safe_dump(spec))
    result=dict(prior=len(old),extra=len(seen),candidate_total=len(old)+len(seen),
                extra_materialized=len(paths),training_list=len(train),approved=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    main()
