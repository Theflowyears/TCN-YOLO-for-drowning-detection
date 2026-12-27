"""Flag near-duplicate images across SeaDronesSee downloads, local Sea and V2 train.

The dHash radius is a review rule. It neither confirms identity nor signs off new frames.
"""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np
from v3_sources import ROOT,OUT,dump,digest,now


def fingerprint(p):
    arr=cv2.imread(str(p),cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if arr is None:
        raise ValueError('cannot decode '+str(p))
    tiny=cv2.resize(arr,(9,8),interpolation=cv2.INTER_AREA)
    return digest(p),int.from_bytes(np.packbits(tiny[:,1:]>tiny[:,:-1]).tobytes(),'big')


def band_keys(value):
    # At most four different bits must leave at least one of five bands intact.
    for i in range(5):
        yield i,(value>>(13*i)) & 8191


def find(rows):
    idx=defaultdict(list)
    for path,h,x,is_new in rows:
        keys=list(band_keys(x))
        if is_new:
            candidates={item for k in keys for item in idx[k]}
            close=sorted(((x^x2).bit_count(),p,h==h2) for p,h2,x2 in candidates if (x^x2).bit_count()<=4)
            if close:
                yield dict(path=path,sha256=h,nearest=close[0][1],distance=close[0][0],
                           exact=any(a[2] for a in close),candidates=len(close))
        for k in keys:
            idx[k].append((path,h,x))


def main():
    folder=OUT/'sea'
    base=set()
    for d in [ROOT.parent/'video/seadronessee/data/images',ROOT/'data/external/rescue_v2_candidates/seadronessee']:
        base.update(d.rglob('*.jpg'))
    base.update(Path(s) for s in (OUT.parents[1]/'dual_v2/unique_train.txt').read_text(encoding='utf-8-sig').splitlines())
    current={ROOT/r['path']:r for r in map(json.loads,(folder/'manifest.jsonl').read_text().splitlines())
             if r.get('status')=='pending_review'}
    from v3_sources_verify import verify
    upstream=verify(folder,current.values())
    if upstream['validation_overlap']:
        raise ValueError('validation contamination, quarantine separately')
    paths=sorted(base)+sorted(current)
    with ThreadPoolExecutor(4) as pool:
        fingerprints=list(pool.map(fingerprint,paths))
    if any(current[p]['sha256']!=h for p,(h,x) in zip(paths,fingerprints) if p in current):
        raise ValueError('cache changed')
    alerts=list(find((p.as_posix(),h,x,p in current) for p,(h,x) in zip(paths,fingerprints)))
    dump(folder/'near_candidates.json',alerts)
    groups=Counter((r.get('flight') or {}).get('source') or 'unknown' for r in current.values())
    report=dict(checked=now(),prior_files=len(base),new_images=len(current),
                flagged=len(alerts),exact=sum(r['exact'] for r in alerts),source_counts=dict(groups),
                screening='dHash64 distance <=4 against prior Sea, V2 train and earlier new images. No auto approval.')
    report['net_new_exact']=len(current)-report['exact']
    status={r['path']:('duplicate' if r['exact'] else 'near_candidate') for r in alerts}
    with (folder/'screened.jsonl').open('w',encoding='utf8') as out:
        for p,r in sorted(current.items()):
            print(json.dumps(dict(r,screening=status.get(p.as_posix(),'pending_review'))),file=out)
    dump(folder/'similarity.json',report)
    print({k:v for k,v in report.items() if k!='source_counts'})


if __name__=='__main__':
    main()
