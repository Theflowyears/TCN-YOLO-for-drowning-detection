"""Pinned CLIP files for independent, auxiliary role screening."""
from pathlib import Path
import hashlib,json
import requests

OUT=Path('outputs/experiments/dual_v3/annotation/teacher')
REV='6b7c523703ae26e39be4b03774966f8571c7f523'
REPO='Xenova/clip-vit-base-patch32'
FILES=['onnx/vision_model_quantized.onnx','onnx/text_model_quantized.onnx','tokenizer.json','preprocessor_config.json']


def check(path,row):
    data=path.read_bytes()
    if len(data)!=row['size']:raise ValueError(path)
    if 'lfs' in row:
        if hashlib.sha256(data).hexdigest()!=row['lfs']['sha256']:raise ValueError(path)
    elif hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=row['blobId']:
        raise ValueError(path)


def fetch():
    OUT.mkdir(parents=True,exist_ok=True)
    catalog=OUT/'catalog.json'
    if not catalog.exists():
        r=requests.get(f'https://huggingface.co/api/models/{REPO}?blobs=true',timeout=20)
        r.raise_for_status()
        if r.json()['sha']!=REV:raise ValueError('model revision')
        catalog.write_bytes(r.content)
    meta=json.loads(catalog.read_bytes())
    if meta['sha']!=REV:raise ValueError('revision changed')
    for name in FILES:
        row=next(x for x in meta['siblings'] if x['rfilename']==name)
        p=OUT/Path(name).name
        if not p.exists():
            r=requests.get(f'https://huggingface.co/{REPO}/resolve/{REV}/{name}',timeout=90)
            r.raise_for_status()
            part=p.with_suffix('.part')
            part.write_bytes(r.content)
            check(part,row)
            part.replace(p)
        check(p,row)
        print(name,flush=True)


if __name__=='__main__':
    fetch()
