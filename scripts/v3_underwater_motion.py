"""Diagnostic only: ordering in selected UDDD train images is not a physical video clock."""
import hashlib,json,zipfile
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from v3_underwater import D,LABELS,O,read,sha
from v3_pair import features,motion_patch,iou

OUT=O/'motion/UDDD_index'


def windows(records):
    seq=[]
    for row in records:
        if seq:
            last=seq[-1]
            if row['frame']<=last['frame']:raise ValueError('bad frame order')
            if (row['frame']-last['frame']>4 or iou(row['box'],last['box'])<.50 or
                cv2.absdiff(row['thumb'],last['thumb']).mean()>25):
                seq=[]
        seq.append(row)
        if row['frame']-seq[0]['frame']>=15:
            first=row['frame']-15
            keep={r['frame']:r for r in seq if r['frame']>=first}
            if len(keep)>=12:
                yield [keep.get(i) for i in range(first,first+16)]
                seq=[]
            else:
                seq=[r for r in seq if r['frame']>first]


def samples(archive,registry):
    seen=set()
    with zipfile.ZipFile(archive) as z:
        if z.read('datasets/labels/train/classes.txt').decode().splitlines()!=LABELS:raise ValueError('bad classes')
        names=[n for n in z.namelist() if n.startswith('datasets/images/train/frame_') and n.endswith('.jpg')]
        number=lambda n:int(Path(n).stem.split('_')[-1])
        for name in sorted(names,key=number):
            f=number(name)
            label,x,y,w,h=map(float,z.read(name.replace('/images/','/labels/')[:-4]+'.txt').split())
            raw=z.read(name)
            digest=hashlib.sha256(raw).hexdigest()
            if digest in seen or registry.get(f)!=(digest,label):raise ValueError('changed frame identity')
            seen.add(digest)
            box=[max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)]
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            patch=motion_patch(image,box)
            if patch is None:raise ValueError('invalid crop')
            yield dict(frame=f,box=box,patch=patch,label=int(label),sha256=digest,
                       thumb=cv2.cvtColor(cv2.resize(image,(64,36)),cv2.COLOR_BGR2GRAY))
    if len(seen)!=len(registry):raise ValueError('missing original frames')


def extract():
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    info=read(D/'source.json')
    archive=D/info['file']
    with archive.open('rb') as fp:
        if info['license']!='cc-by-4.0' or hashlib.file_digest(fp,'md5').hexdigest()!=info['md5']:
            raise ValueError('unverified archive')
    ref=O/'semantic/underwater/features.pt'
    rows=torch.load(ref,weights_only=True)['rows']
    registry={r['frame']:(r['sha256'],r['label']) for r in rows}
    if len(registry)!=len(rows):raise ValueError('repeated ids')
    source=sha(archive)
    key=[source,sha(ref),sha(__file__),sha('scripts/v3_pair.py'),sha('src/drone_rescue/temporal/motion.py'),
         sha('src/drone_rescue/temporal/kinematics.py')]
    path=OUT/'index.pt'
    if path.exists():
        if torch.load(path,weights_only=True)['key']!=key:raise ValueError('stale UDDD extraction')
        return
    result=[]
    for seq in windows(samples(archive,registry)):
        # features() scales seconds by 30. Divide by 30 to preserve one index unit per slot, not measured FPS.
        x,m=features([(r['frame']/30,r['box'],r['patch']) if r else None for r in seq])
        ids=[r['frame'] if r else None for r in seq]
        labels=[r['label'] if r else -100 for r in seq]
        if not torch.isfinite(x).all():raise ValueError('invalid features')
        result.append(dict(frames=ids,labels=labels,x=x,mask=m,endpoint=labels[-1]))
    counts=Counter(r['endpoint'] for r in result)
    report=dict(diagnostic_only=True,source=source,training_images=len(rows),windows=len(result),
                counts=counts,used_images=sum(int(r['mask'].sum()) for r in result),approved_frames=0,
                split='publisher_train_only',timebase='unverified image index',identity='unverified continuity proxy')
    torch.save(dict(key=key,report=report,windows=result),path)
    (OUT/'inventory.json').write_text(json.dumps(dict(**report,index_sha256=sha(path)),indent=2))
    print(report)


if __name__=='__main__':extract()
