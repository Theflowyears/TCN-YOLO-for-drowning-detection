"""Generate a review queue exclusively from new V3 acquisitions.

No V2 blind candidate inventory is used as a source of clips. Published
train-only stills and unresolved Malta sessions are reported as exclusions.
No selection, training, sign-off or label assignment takes place here.
"""
from pathlib import Path
import json
from collections import Counter
import hashlib
from v3_track_eval import SCENES,OUT,ROOT
from historical_holdouts import protection


def read(path,default):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else default


def suggest(r):
    topic=r['topic']
    if 'underwater' in r['title'].casefold():
        return []
    if topic=='aerial_surf':
        return ['tiny','waves']
    if topic in ('beach_haifa','bat_galim','netanya','surfing'):
        return ['waves','occlusion']
    if topic in ('floating','pool_drills','butterfly'):
        return ['single']
    return ['crossing','crowd']


def inventory(folder,excluded):
    sources=read(folder/'sources.json',[])
    downloads={r['pageid']:r for r in read(folder/'downloads.json',[])}
    manifest=folder/'manifest.jsonl'
    if manifest.is_file():
        downloads.update((r['pageid'],r) for r in map(json.loads,manifest.read_text(encoding='utf-8-sig').splitlines()))
    seen=set()
    files=[]
    for row in sources:
        r=downloads.get(row['pageid'],row)
        if r.get('blind') or r.get('split') in ('blind','test','regression'):
            continue
        suggestions=suggest(r)
        state='not_acquired'
        if r.get('status')=='blocked':
            state='download_blocked'
        if r.get('status')=='pending_review' and r.get('path'):
            p=(ROOT/r['path']).resolve()
            if not p.is_relative_to(folder.resolve()) or not p.is_file():
                state='unavailable'
            else:
                with p.open('rb') as f:
                    h=hashlib.file_digest(f,'sha256').hexdigest()
                if h in excluded or h in seen or h!=r.get('sha256'):
                    state='excluded'
                else:
                    state='pending_identity_review'
                    seen.add(h)
        files.append(dict(pageid=r['pageid'],title=r['title'],source=r['source'],license=r.get('license'),
                          state=state,sha256=r.get('sha256'),manual_screening_topics=suggestions,
                          approved=False,split=None,reason='unknown session, role and complete person IDs'))
    sea=[read(f,{}) for f in sorted((folder/'sea').glob('[0-9]*.json'))]
    malta=read(folder/'malta/manifest.json',[])
    return dict(diagnostic_only=True,approved=0,independent_groups=0,
                required=dict(clips=80,groups=12,per_scene=10),
                missing=dict(clips=80,groups=12,by_scene={k:10 for k in SCENES}),
                scope='New acquisition inventory only. Screening topics are search hints, not annotations. '
                      'No allocation before source reconciliation, rights review and exhaustive identity annotation.',
                excluded_collections=dict(
                    sea=dict(files=len(sea),reason='Training stills without identity ground truth, not a video development set'),
                    malta=dict(files=len(malta),reason='Overlapping Malta session lineage unresolved')),
                states=dict(Counter(r['state'] for r in files)),candidates=files)


def main():
    history=protection(ROOT/'outputs/joint')
    if history['missing']:
        raise ValueError('cannot check historical source exposure')
    excluded=set(history['blocked']['hash'])
    v2=OUT.parents[1]/'dual_v2/tracks.jsonl'
    excluded.update(row['source_sha256'] for row in map(json.loads,v2.read_text().splitlines()))
    report=inventory(OUT.parent/'acquisition',excluded)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'development_candidates.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(report['states'],report['excluded_collections'],report['missing'])


if __name__=='__main__':
    main()
