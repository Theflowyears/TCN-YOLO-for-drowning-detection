"""Screen automatic control tracks for pool fixtures. Never assigns a behavior role."""
from collections import Counter
from unittest.mock import patch
from PIL import Image, ImageOps
import numpy as np
from v3_auto_review import OUT, R, REV, WEIGHT, rows, prepare, read, sha
from v3_sources import dump
import v3_water_context as water

FIXTURES = ['a pair of stadium floodlights on a pole against a blue sky',
            'a street lamp on a pole', 'a surveillance camera mounted on a post',
            'a lamp hanging from a wire']
OTHER = ['a person swimming in a pool','a distant human head above the water',
         'a person standing on the pool deck','a person diving into a pool',
         'splashing water','an empty blue sky']
DEST = OUT/'fixtures.json'


def classify(scores,context):
    scores = np.asarray(scores)
    if scores.shape!=(5,len(FIXTURES+OTHER)) or not np.isfinite(scores).all() or len(context)!=5:
        raise ValueError('incomplete crop evidence')
    margins = scores[:,:len(FIXTURES)].max(1)-scores[:,len(FIXTURES):].max(1)
    if any(x['previous'] or x['competing'] or x['ambiguous'] for x in context):
        return 'person_evidence_conflict'
    if np.all(margins>.01):
        return 'quarantine_fixture'
    return 'unresolved'


def main():
    original = OUT/'automatic.json'
    baseline = read(original)
    expanded = read(OUT/'context.json')
    sources,jobs,excluded = prepare()
    if (baseline['teacher']!=REV or expanded['baseline']!=sha(original) or
            baseline['registry_sha256']!=sha(R/'registry.sqlite') or
            expanded['weights']!=baseline['detector'] or baseline['detector']!=sha(WEIGHT)):
        raise ValueError('stale person evidence')
    wide = {r['track']:r for r in expanded['records']}
    controls = {t['id']:t for t in rows('tracks') if t['batch']=='R04' and t['origin']=='auto'}
    seen = set()
    for h in {t['source_sha256'] for t in controls.values()}:
        if sources[h]['group_id']!='malta:held_together' or sha(sources[h]['path'])!=h:
            raise ValueError('invalid control origin')
    with patch.object(water,'PROMPTS',FIXTURES+OTHER):
        encode = water.encoder()
    records = []
    counts = Counter()
    for r in baseline['rows']:
        k = r['track']
        if k not in controls:
            continue
        h = controls[k]['source_sha256']
        if k in seen or k in excluded or h!=r['source_sha256'] or h!=wide[k]['source_sha256']:
            raise ValueError('wrong track')
        seen.add(k)
        observations = r['observations']
        context = wide[k]['observations']
        if [x['frame'] for x in observations]!=[f for f in sorted(jobs[h]) if k in dict(jobs[h][f])]:
            raise ValueError('wrong sampled frames')
        images = []
        for x,y in zip(observations,context,strict=True):
            path = OUT/'crops'/x['file']
            if (x['frame']!=y['frame'] or x['competing']!=y['previous'] or
                    x['track']!=k or x['source_sha256']!=h or sha(path)!=x['sha256']):
                raise ValueError('unpaired context')
            with Image.open(path) as im:
                images.append(np.asarray(ImageOps.fit(im.convert('RGB'),(224,224),method=Image.Resampling.BICUBIC)))
        scores = encode(images)
        state = classify(scores,context)
        counts[state]+=1
        records.append(dict(track=k,source_sha256=h,state=state,scores=scores.tolist(),
                            evidence=[dict(file=x['file'],frame=x['frame'],sha256=x['sha256']) for x in observations]))
        print(k,state,flush=True)
    if seen!=set(controls):
        raise ValueError('missing controls')
    states = {r['track']:r['state'] for r in records}
    windows = Counter()
    frames = set()
    for w in rows('windows'):
        k = w['track']
        if k in states:
            windows[states[k]]+=1
            if states[k]=='quarantine_fixture':
                import json
                frames.update((controls[k]['source_sha256'],f) for f in json.loads(w['frame_ids']))
    report = dict(diagnostic_only=True,approved_frames=0,blind=0,teacher=REV,code=sha(__file__),
                  baseline=sha(original),wide=sha(OUT/'context.json'),encoder=sha(water.__file__),
                  registry=sha(R/'registry.sqlite'),windows_index=sha(R/'windows.jsonl'),
                  prompts=FIXTURES+OTHER,counts=counts,windows=windows,isolated_unique_frames=len(frames),
                  rows=records,limitation='Five samples per track. No role labels or independent confirmation.')
    dump(DEST,report)
    print(counts,windows,len(frames))


if __name__=='__main__':
    main()
