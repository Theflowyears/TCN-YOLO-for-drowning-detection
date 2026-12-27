"""Quantify potential visual overlap separately from confirmed keyframe provenance."""
from itertools import combinations
from collections import Counter
from v3_detector_frames import OUT, V, sha, read, dump, validate
from v3_sources_similarity import fingerprint
from pathlib import Path


def run():
    path=OUT/'manifest.json'
    rows=read(path)['rows']
    validate(rows)
    ref=V/'acquisition/sea_mot/reference.json'
    candidates=[r for r in read(ref)['rows'] if 'v2_train' in r['roles']]
    if len(candidates)!=7807:raise ValueError('missing historical exposure records')
    images={}
    hits=[]
    for r in rows:
        h,d=fingerprint(OUT/r['image'])
        if h!=r['image_sha']:raise ValueError('changed frame')
        images[h]=d
        near=min(((d^k['dhash']).bit_count(),k['sha256']) for k in candidates)
        if near[0]<=4:hits.append(dict(image=h,distance=near[0],v2=near[1],split=r['split']))
    pairs=[]
    for a,b in combinations(rows,2):
        x,y=a['image_sha'],b['image_sha']
        dist=(images[x]^images[y]).bit_count()
        if dist<=4:
            pairs.append(dict(left=x,right=y,distance=dist,
                split='cross' if a['split']!=b['split'] else a['split']))
    result=dict(code=sha(__file__),manifest=sha(path),reference=sha(ref),fingerprints=images,
        radius=4,historical=hits,pairs=pairs,pair_counts=Counter(r['split'] for r in pairs),
        v2_counts=Counter(r['split'] for r in hits),diagnostic_only=True,approved_frames=0,blind=0)
    dump(OUT/'similarity.json',result)
    print(result['pair_counts'],result['v2_counts'])


if __name__=='__main__':
    run()
