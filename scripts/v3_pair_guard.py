"""Check detector folds and original clocks before building any V3 pair features."""
from collections import Counter
import json
from pathlib import Path

from prepare_dual import canonical, components, sha
from v3_video import check_clock


def validate_folds(rows, folds):
    if set(folds) != set('01234'):
        raise ValueError('expected five detector folds')
    components(rows)
    aliases = {}
    owners = {}
    for row in rows:
        group = row['canonical_group']
        aliases[canonical(row['group'])] = group
        index = str(row['fold'])
        if index not in folds or owners.setdefault(group,index) != index:
            raise ValueError('same source assigned to multiple detector folds')
    def normalized(names):
        if not isinstance(names,list) or not names or any(not isinstance(n,str) or not n.strip() for n in names):
            raise ValueError('missing detector source groups')
        return {aliases.get(g,g) for g in map(canonical,names)}
    held_by = {}
    lineage = {}
    for index,fold in folds.items():
        held = normalized(fold['heldout_groups'])
        train = normalized(fold['train_groups'])
        if held & train:
            raise ValueError('detector training contains held-out group')
        for group in held:
            if held_by.setdefault(group,index) != index:
                raise ValueError('duplicate held-out detector group')
        hashes = fold['train_sha256']
        if not isinstance(hashes,list) or not hashes or not all(isinstance(h,str) for h in hashes):
            raise ValueError('missing detector source digests')
        hashes = {h.lower() for h in hashes}
        if any(len(h)!=64 or set(h)-set('0123456789abcdef') for h in hashes):
            raise ValueError('invalid detector source digest')
        if lineage.setdefault(fold['detector_sha256'],(train,hashes))!=(train,hashes):
            raise ValueError('same detector has inconsistent training history')
        for row in rows:
            if row['canonical_group'] in held and any(
                    row.get(key) and row[key].lower() in hashes
                    for key in ('source_sha256','parent_sha256')):
                raise ValueError('detector training contains held-out video or parent')
    if any(held_by.get(g)!=f for g,f in owners.items()):
        raise ValueError('detector held-out assignment mismatch')
    return owners


def sample_clock(path,frames):
    if not frames or any(type(f)!=int or f<0 for f in frames) or frames!=sorted(set(frames)):
        raise ValueError('invalid sample order')
    clock = check_clock(path,frames[0],frames[-1]+1)
    fps = clock['fps']
    if not 10<=fps<1000:
        raise ValueError('unsupported sample clock')
    for i,f in enumerate(frames):
        if f!=frames[0]+round(i*(fps/10)):
            raise ValueError(f'10 Hz sample drift at slot {i}, frame {f}')
    return clock


def preflight(rows,folds):
    owners = validate_folds(rows,folds)
    clocks = []
    for r in rows:
        clock = sample_clock(r['path'],[q['frame'] for q in r['observations']])
        clocks.append(dict(clock,track_id=r['track_id'],source_sha256=r['source_sha256']))
    return dict(group_fold=owners,clocks=clocks,guard_sha256=sha(__file__),
                clock_sha256=sha(Path(__file__).with_name('v3_video.py')))


def audit_registry(registry):
    def load(name):
        return list(map(json.loads,(registry/(name+'.jsonl')).read_text(encoding='utf8').splitlines()))
    sources = {r['sha']:r for r in load('sources')}
    frames = {}
    for r in load('frames'):
        frames.setdefault(r['track'],[]).append(r['frame'])
    results = []
    for t in load('tracks'):
        source = sources[t['source_sha256']]
        ids = sorted(frames[t['id']])
        result = dict(track=t['id'],origin=t['origin'],source_sha256=t['source_sha256'],slots=len(ids))
        try:
            result['clock'] = sample_clock(source['path'],ids)
            if result['clock']['fps']!=source['fps']:
                raise ValueError('registry fps mismatch')
        except ValueError as e:
            result['error'] = str(e)
        results.append(result)
    return dict(diagnostic_only=True,registry_sha256=sha(registry/'registry.sqlite'),
                guard_sha256=sha(__file__),tracks=len(results),
                passed=Counter(r['origin'] for r in results if 'error' not in r),
                failed=Counter(r['origin'] for r in results if 'error' in r),rows=results)


if __name__=='__main__':
    root = Path('outputs/experiments/dual_v3')
    report = audit_registry(root/'registry')
    with (root/'reports/pair_clocks.json').open('x',encoding='utf8') as fp:
        json.dump(report,fp,ensure_ascii=False,indent=2)
    print(report['passed'],report['failed'])
