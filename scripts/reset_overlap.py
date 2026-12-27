"""Incremental quarantine-only screen over the V3 video inventory."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import hashlib
import json
import os
import re

from reset_inventory import OUT as ORIGINAL, ROOT, V3, compare, identify

DEST = V3 / 'registry/reset_overlap'


def source_key(path):
    p = Path(path)
    m = re.fullmatch(r'([0-9]+)(?:\.assembled)?', p.stem)
    if m and any(part.startswith(('dvids', 'reset_public', 'reset_surf', 'reset_collect', 'behavior4', 'rescue_')) for part in p.parts):
        return 'dvids:' + m[1]
    m = re.fullmatch(r'(DJI_\d{4}_\d{4}_\d+m)(?:_\d+)?', p.stem)
    if m and p.parent.name.startswith('mobdrone_'):
        return 'mobdrone:' + m[1]
    return None


def classify(a, b):
    if a['sha256'] == b['sha256']:
        return 'exact'
    if a['source_key'] and a['source_key'] == b['source_key']:
        return 'same_source'
    x, y = a['screen_hashes'], b['screen_hashes']
    if not compare(x, y):
        return None
    # A pair of detailed exact hashes or three aligned detailed near-hits
    # warrants manual/secondary review. Flat water can match on structure alone.
    def detailed(h):
        return len(set(bytes.fromhex(h))) >= 4
    if sum(map(detailed, set(x) & set(y))) >= 2:
        return 'suspect'
    aligned = {u:v for u,v in zip(x,y) if detailed(u) and detailed(v)
               and (int(u,16)^int(v,16)).bit_count() <= 4}
    return 'suspect' if len(set(aligned.values())) >= 3 else 'weak'


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines()]


def save(name, data):
    tmp = DEST / f'{name}.{os.getpid()}.tmp'
    if isinstance(data, list):
        data = ''.join(json.dumps(x)+'\n' for x in data)
    else:
        data = json.dumps(data, indent=2)
    tmp.write_text(data, encoding='utf8')
    tmp.replace(DEST / name)


def scan(p, cache):
    stat = p.stat()
    rel = p.relative_to(ROOT).as_posix()
    old = cache.get(rel)
    if old and stat.st_size == old['bytes'] and old.get('mtime_ns') == stat.st_mtime_ns:
        return old
    if old:
        with p.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != old['sha256']:
                raise ValueError('changed input: ' + rel)
        row = old.copy()
    else:
        row = identify(p)
        if row['container_frames'] < 1 or not row['fps']:
            raise ValueError('unreadable input: ' + rel)
    if p.stat().st_mtime_ns != stat.st_mtime_ns:
        raise ValueError('input in progress: ' + rel)
    row.update(source_key=source_key(rel), mtime_ns=stat.st_mtime_ns, training_approved=False)
    return row


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    cache = {x['path']:x for x in lines(ORIGINAL/'assets.jsonl')}
    if (DEST/'assets.jsonl').exists():
        cache.update({x['path']:x for x in lines(DEST/'assets.jsonl')})
    paths = sorted(p for root in (ROOT/'data/external', V3/'acquisition')
                   for p in root.rglob('*') if p.is_file() and p.suffix.lower() in
                   {'.mp4','.avi','.mov','.webm','.mkv','.m4v'})
    missing = set(cache) - {p.relative_to(ROOT).as_posix() for p in paths}
    if missing:
        raise ValueError('missing inputs: ' + str(sorted(missing)))
    with ThreadPoolExecutor(3) as pool:
        assets = list(pool.map(lambda p: scan(p,cache), paths))
    save('assets.jsonl', assets)
    previous = {tuple(sorted((r['a'],r['b']))):r['reason'] for r in lines(ORIGINAL/'overlap.jsonl')}
    pairs = []
    for a,b in combinations(assets,2):
        reason = classify(a,b)
        if reason:
            x,y = sorted((a['path'],b['path']))
            pairs.append(dict(a=x,b=y,reason=reason,previous=previous.pop((x,y),None),
                              hold=True))
    if previous:
        raise ValueError('lost earlier candidates')
    save('pairs.jsonl',pairs)
    summary = dict(total=len(assets),unique=len({x['sha256'] for x in assets}),
                   sparse=sum(len(set(x['screen_hashes']))<2 for x in assets),
                   pairs=Counter(x['reason'] for x in pairs),
                   legacy_visual=Counter(x['reason'] for x in pairs if x['previous']=='visual_review'),
                   extra=Counter(x['reason'] for x in pairs if x['previous'] is None),
                   approved_increment=0, note='Weak and suspect are screening queues only. Source keys group exports and related segments, not proof of duplicate frames. No automatic release.')
    save('summary.json',summary)
    print(summary)


if __name__ == '__main__':
    main()
