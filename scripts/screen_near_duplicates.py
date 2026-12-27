"""Flag candidate collisions with existing data before any new source admission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import cv2
import numpy as np


ROOT=Path(__file__).resolve().parents[1]


def fingerprint(path):
    image=cv2.imread(str(path),cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if image is None:
        raise OSError(path)
    low=cv2.dct(cv2.resize(image,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].ravel()
    return np.packbits(low>np.median(low[1:]))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    manifest=[json.loads(r) for r in (args.index/"sources.jsonl").read_text().splitlines()]
    old=[Path(r['path']) for r in manifest]
    mirror=ROOT/"outputs/joint/person_clean_mirror/images"
    held=sorted((mirror/"val_clean").glob("*.jpg"))+sorted((mirror/"test_clean").glob("*.jpg"))
    cache=args.index/"phash.npz"
    with ThreadPoolExecutor(3) as pool:
        hashes=list(pool.map(digest,old+held))
    if hashes[:len(old)] != [r['sha256'] for r in manifest]:
        raise ValueError('training images changed since audit')
    base=None
    if cache.exists():
        with np.load(cache) as z:
            if z["paths"].tolist()!=[str(p) for p in old+held]:
                raise ValueError("changed image manifest")
            if 'digests' in z and z['digests'].tolist()==hashes:
                base=z['vectors']
    if base is None:
        with ThreadPoolExecutor(3) as pool:
            base=np.stack(list(pool.map(fingerprint,old+held)))
        np.savez(cache,paths=[str(p) for p in old+held],vectors=base,digests=hashes)
    fresh=[p for p in sorted((ROOT/"data/external/rescue_v2_candidates").rglob("*.jpg"))
           if p.with_name(p.name+".json").exists()]
    screened={}
    for path in fresh:
        screened[str(path)]=digest(path)
        if screened[str(path)]!=json.loads(path.with_name(path.name+'.json').read_text('utf8'))['sha256']:
            raise ValueError(f'candidate changed: {path}')
    all_paths=old+held+fresh
    vectors=np.vstack([base,np.stack([fingerprint(p) for p in fresh])]) if fresh else base
    bits=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(axis=1,dtype=np.uint8)
    conflicts=[]
    for i in range(len(old),len(all_paths)):
        ref=len(old) if i<len(old)+len(held) else i
        dist=bits[vectors[:ref]^vectors[i]].sum(axis=1)
        for k in np.flatnonzero(dist<=5):
            conflicts.append(dict(path=str(all_paths[i]),match=str(all_paths[k]),distance=int(dist[k]),
                                  kind="historical_holdout" if ref==len(old) else "new_source"))
    result=dict(training=len(old),heldout=len(held),new=len(fresh),pairs=len(conflicts),
                potential_holdout_pairs=sum(c["kind"]=="historical_holdout" for c in conflicts),
                screened=screened,pending_review=conflicts)
    args.out.write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k not in ("pending_review","screened")})


if __name__=="__main__":
    main()

