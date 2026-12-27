"""Pin only public SeaDronesSee MOT training annotations. No enrollment or test data."""
import hashlib,json,shutil,time
from pathlib import Path
import requests
from datetime import datetime,timezone

DEST=Path('outputs/experiments/dual_v3/acquisition/sea_mot')
REV='5fb68ef5493b6e3df5032164acc741870ca0a54e'
BASE=f'https://huggingface.co/datasets/ObjEarth/ObjEarth-Data/resolve/{REV}/SeaDronesSee/MOT/'
LABEL=BASE+'annotations/instances_train_objects_in_water.json'
PIN='7efc2fcac9a180e50712335f8756b6d3f367571e65b9fc091e131725fccacea3'
ZIP=BASE+'SeaDronesSee_MOT_jpg_compressed.zip'
SIZE=29588897110


def annotations():
    DEST.mkdir(exist_ok=True)
    path=DEST/'train.json'
    if not path.exists():
        if shutil.disk_usage(DEST).free<26<<30:raise ValueError('disk reserve')
        for i in range(4):
            try:
                r=requests.get(LABEL,timeout=(10,80))
                r.raise_for_status()
                if len(r.content)!=37213901 or hashlib.sha256(r.content).hexdigest()!=PIN:
                    raise ValueError('training annotation digest mismatch')
                path.with_suffix('.part').write_bytes(r.content)
                path.with_suffix('.part').rename(path)
                break
            except requests.RequestException as e:
                print(type(e).__name__,getattr(e.response,'status_code',None),flush=True)
                if i==3 or getattr(e.response,'status_code',500)<500:raise RuntimeError('annotation request failed') from None
                time.sleep(2**i)
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PIN:raise ValueError('local mismatch')
    return json.loads(raw)


if __name__=='__main__':
    d=annotations()
    print(d.keys(),len(d['images']),len(d['annotations']))
    print(d['images'][0],d['annotations'][0],d['categories'][:10])
