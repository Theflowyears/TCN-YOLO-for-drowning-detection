"""Publisher-box diagnostic only. UDDD image indices have no verified clock or track identities."""
from pathlib import Path
import hashlib, time, zipfile
import cv2
import numpy as np
import torch
import v3_underwater_motion as source
from run_v3 import O, read, sha
from drone_rescue.temporal.video_clip import Swin3DMultiScaleEncoder, crop_square_rgb

OUT = O/'semantic/UDDD_index'
INDEX = source.OUT/'index.pt'
CACHE = OUT/'crops.pt'


def make_inputs(crops):
    if len(crops)!=16 or crops[-1] is None or sum(c is not None for c in crops)<12:
        raise ValueError('insufficient observed slots')
    # Neutral RGB padding, retained as explicit missing positions. Static is a counterfactual only.
    return [[np.stack([np.full_like(end, 127) if c is None else c[k] if seq else end
                       for c in crops]) for seq in (True,False)]
            for k,end in enumerate(crops[-1])]


def identity():
    info=read(source.D/'source.json')
    archive=source.D/info['file']
    path=O/'semantic/underwater/features.pt'
    frozen=torch.load(INDEX,weights_only=True)
    if (sha(INDEX)!=read(source.OUT/'inventory.json')['index_sha256'] or
        frozen['key'][:3]!=[sha(archive),sha(path),sha(source.__file__)] or info['license']!='cc-by-4.0'):
        raise ValueError('source changed')
    ck=Path(torch.hub.get_dir())/'checkpoints'
    weights={}
    for name in ('swin3d_t-7615ae03.pth','r2plus1d_18-91a641e6.pth'):
        digest=sha(ck/name)
        if not digest.startswith(Path(name).stem.split('-')[-1]):
            raise ValueError('encoder digest')
        weights[name]=digest
    key=dict(index=sha(INDEX),weights=weights,code=sha(__file__),torch=str(torch.__version__),
             encoder=sha('src/drone_rescue/temporal/video_clip.py'),diagnostic_only=True)
    return key,frozen['windows'],archive,path


def extract():
    start=time.monotonic()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    key,rows,archive,path=identity()
    if CACHE.exists():
        if torch.load(CACHE,weights_only=True)['key']!=key:
            raise ValueError('changed extraction recipe')
        return
    device=torch.device('cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>1250*2**20 else 'cpu')
    model=Swin3DMultiScaleEncoder().eval().to(device)
    registry={r['frame']:r for r in torch.load(path,weights_only=True)['rows']}
    ids=[]
    embeddings=[]
    used=set()
    print('device',device)
    with zipfile.ZipFile(archive) as z:
        files={int(Path(s).stem.split('_')[-1]):s for s in z.namelist()
               if s.startswith('datasets/images/train/frame_') and s.endswith('.jpg')}
        for i,row in enumerate(rows):
            if row['endpoint'] not in (0,2):
                continue
            crops=[]
            for f,y in zip(row['frames'],row['labels'],strict=True):
                if f is None:
                    crops.append(None)
                    continue
                name=files[f]
                raw=z.read(name)
                label,x,h,w,b=map(float,z.read(name.replace('/images/','/labels/')[:-4]+'.txt').split())
                if (f in used or hashlib.sha256(raw).hexdigest()!=registry[f]['sha256']
                    or label!=y or y!=registry[f]['label']):
                    raise ValueError('unaligned or repeated source')
                used.add(f)
                box=(max(0,x-w/2),max(0,h-b/2),min(1,x+w/2),min(1,h+b/2))
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                crops.append([crop_square_rgb(image,box,scale=s,out_size=n) for s,n in ((2.2,160),(1.65,112),(2.2,112))])
            feat=model.encode_batch(*make_inputs(crops),device).cpu()
            if feat.shape!=(2,2048) or not torch.isfinite(feat).all():
                raise ValueError('invalid embedding')
            ids.append(i)
            embeddings.append(feat)
            if len(ids)%25==0:print(len(ids),time.monotonic()-start)
    data=dict(key=key,ids=ids,x=torch.stack(embeddings),masks=torch.stack([rows[i]['mask'] for i in ids]),
              unique=len(used),device=str(device),elapsed=time.monotonic()-start,
              peak_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
    torch.save(data,CACHE.with_suffix('.tmp'))
    CACHE.with_suffix('.tmp').rename(CACHE)
    print(len(ids),data['unique'],data['peak_bytes'],data['elapsed'])


if __name__=='__main__':
    extract()
