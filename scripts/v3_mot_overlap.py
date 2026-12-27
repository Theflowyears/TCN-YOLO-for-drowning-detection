"""Cross-check original-frame and near-image exposure against local detector assets."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict,Counter
from pathlib import Path
import json
from v3_sources_similarity import fingerprint,band_keys,ROOT,OUT,digest,dump

FOLDER=OUT/'sea_mot'


def references():
    refs=defaultdict(set)
    for d in [ROOT.parent/'video/seadronessee/data/images',ROOT/'data/external/rescue_v2_candidates/seadronessee']:
        for p in d.rglob('*.jpg'):refs[p].add('local')
    for line in (OUT.parents[1]/'dual_v2/unique_train.txt').read_text(encoding='utf-8-sig').splitlines():
        refs[Path(line)].add('v2_train')
    for r in map(json.loads,(OUT/'sea/manifest.jsonl').read_text().splitlines()):
        if r.get('status')=='pending_review':refs[ROOT/r['path']].add('sea_candidate')
    return refs


def build():
    refs=references()
    with ThreadPoolExecutor(2) as workers:
        rows=[dict(path=p.as_posix(),roles=sorted(refs[p]),sha256=h,dhash=d) for p,(h,d) in
              zip(refs,workers.map(fingerprint,refs),strict=True)]
    dump(FOLDER/'reference.json',dict(rows=rows,code=digest(Path(__file__))))
    print(len(rows))


def audit():
    index=defaultdict(list)
    refs=FOLDER/'reference.json'
    pack=json.loads(refs.read_text())
    if digest(Path(__file__))!=pack['code']:raise ValueError('changed reference code')
    for r in pack['rows']:
        for key in band_keys(r['dhash']):index[key].append(r)
    manifest=FOLDER/'pilot.json'
    pilot=json.loads(manifest.read_text())
    rows=[]
    for item in pilot['files']:
        h,d=fingerprint(FOLDER/'frames'/f"{item['id']}.jpg")
        if h!=item['sha256']:raise ValueError('changed frame')
        matches={}
        for key in band_keys(d):
            for r in index[key]:
                dist=(r['dhash']^d).bit_count()
                if dist<=4:
                    for role in r['roles']:
                        if role not in matches or (dist,h!=r['sha256'])<(matches[role]['distance'],not matches[role]['exact']):
                            matches[role]=dict(distance=dist,exact=h==r['sha256'],sha256=r['sha256'])
        rows.append(dict(id=item['id'],matches=matches))
    totals={role:dict(flagged=sum(role in r['matches'] for r in rows),
                      exact=sum(r['matches'].get(role,{}).get('exact',False) for r in rows))
            for role in ('v2_train','local','sea_candidate')}
    dump(FOLDER/'overlap.json',dict(code=digest(Path(__file__)),reference=digest(refs),source=digest(manifest),
        totals=totals,diagnostic_only=True,blind=0,approved_frames=0,rows=rows))
    print(totals)


if __name__=='__main__':
    import sys
    if '--references' in sys.argv:build()
    else:audit()

