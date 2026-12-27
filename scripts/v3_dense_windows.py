"""Attribute quarantined windows to observed people without promoting any labels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from v3_dense_review import DEST, rows, read, sha, dump, R, WEIGHT
from v3_mob_pairs import usable


def window_reason(seq, fps, shared, overlap):
    indices = [r['frame'] for r in seq]
    if not indices or any(b<=a for a,b in zip(indices,indices[1:])):
        raise ValueError('invalid candidate window order')
    ids = [r['detection']['track_id'] if r['detection'] else None for r in seq]
    reasons = []
    if overlap.intersection(indices):
        reasons.append('registry_overlap')
    if shared.intersection(ids):
        reasons.append('shared_prediction')
    if any(r['reason']=='competition' for r in seq):
        reasons.append('competition')
    if any(abs((b-a)-fps/10)>1.001 for a,b in zip(indices,indices[1:])):
        reasons.append('irregular_clock')
    pairing = usable(ids,[f/fps for f in indices])
    if pairing!='paired':
        reasons.append(pairing)
    return dict(reason=reasons[0] if reasons else 'geometry_only',flags=reasons,
                frame_ids=indices,predicted_ids=ids,mask=[i is not None for i in ids])


def evaluate():
    progress = DEST/'progress.json'
    snapshot = progress.read_bytes()
    import hashlib
    report = json.loads(snapshot)
    tracks = {r['id']:r for r in rows('tracks') if r['origin']=='auto'}
    owners = {r['track']:r for r in report['rows']}
    overlaps = defaultdict(set)
    for row in rows('identity_overlap'):
        for k in row['tracks']:
            overlaps[k].update(row['overlap_frames'])
    by_track = {}
    rates = {}
    checked = set()
    for h,expected in report['files'].items():
        file = DEST/(h+'.json')
        if sha(file)!=expected:
            raise ValueError('changed detections')
        data = read(file)
        key = data['key']
        if key['source']!=h or key['model']!=sha(WEIGHT):
            raise ValueError('changed source or detector')
        for path,value in key['code'].items():
            if path not in checked and sha(path)!=value:
                raise ValueError('changed review dependency')
            checked.add(path)
        rates[h] = key['fps']
        for k,seq in data['observations'].items():
            if tracks[k]['source_sha256']!=h or k in by_track:
                raise ValueError('wrong source')
            by_track[k] = {r['frame']:r for r in seq}
            if len(by_track[k])!=len(seq):
                raise ValueError('duplicate observed slot')
    counters = defaultdict(Counter)
    flags = Counter()
    paired = set()
    output = []
    for w in rows('windows'):
        k = w['track']
        if k not in tracks:
            continue
        h = tracks[k]['source_sha256']
        ids = json.loads(w['frame_ids'])
        if k in by_track:
            seq = [by_track[k][f] for f in ids]
            detail = window_reason(seq,rates[h],set(owners[k]['shared']),overlaps[k])
            flags.update(detail['flags'])
            if detail['reason']=='geometry_only':
                paired.update((h,f) for f,valid in zip(ids,detail['mask'],strict=True) if valid)
        else:
            detail = dict(reason=owners[k]['reason'] if k in owners else 'pending',frame_ids=ids)
        counters[tracks[k]['batch']][detail['reason']] += 1
        output.append(dict(window=w['id'],track=k,source=h,**detail))
    counts = Counter(r['reason'] for r in output)
    final = DEST/'report.json'
    complete = final.exists() and final.read_bytes()==snapshot
    if complete and (counts['pending'] or set(owners)!=set(tracks) or
                    len(output)!=read(R/'status.json')['quarantined_windows']):
        raise ValueError('incomplete audit')
    summary = dict(diagnostic_only=True,approved_frames=0,blind=0,complete=complete,
                   code=sha(__file__),inputs=hashlib.sha256(snapshot).hexdigest(),
                   windows=sha(R/'windows.jsonl'),overlap=sha(R/'identity_overlap.jsonl'),
                   pairing=sha('scripts/v3_mob_pairs.py'),total=len(output),counts=counts,
                   batches=counters,flags=flags,geometry_unique_frames=len(paired),rows=output)
    dump(DEST/'windows.json',summary)
    print(counts,len(paired),flush=True)
    return complete,summary['inputs']


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    follow = parser.parse_args().follow
    deadline = time.monotonic()+3600
    while True:
        done,previous = evaluate()
        if done or not follow:
            break
        while sha(DEST/'progress.json')==previous and not (DEST/'report.json').exists():
            if time.monotonic()>deadline:
                raise TimeoutError('review unfinished')
            time.sleep(10)
