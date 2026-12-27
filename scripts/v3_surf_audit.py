"""Cross-check additional surf and rescue videos without changing frozen training evidence."""
import json
import time
import argparse
from unittest.mock import patch
from pathlib import Path
import cv2
from v3_dvids_overlap import CACHE, sample, overlaps
from v3_sources import OUT, ROOT, digest, dump
from v3_split import protected, canonical
from v3_sources_dvids import media

DEST = OUT/'rescue_surf'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def pool_groups(fresh,catalog,ids,groups):
    blocked={r['virin'].rsplit('-',1)[0] for r in catalog.values()
             if r['url'].split('/')[4] in ids or canonical('dvids:'+r['url'].split('/')[4]) in groups}
    batches={}
    compilations=set()
    for uid,row in fresh.items():
        # Date and production unit identify a conservative batch, not an independent actor.
        key=row['virin'].rsplit('-',1)[0]
        batches.setdefault(key,[]).append(uid)
        if key=='200101-O-BT843' and ('whole-video' in row['url'] or 'full-series' in row['url']):
            compilations.add(uid)
    return batches,compilations,{uid for key in blocked for uid in batches.get(key,[])}


def main(pool=False):
    cv2.setNumThreads(1)
    groups, hashes, ids = protected()
    reserved_ids=ids.copy()
    source = CACHE/'report.json'
    samples = {}
    for uid, row in read(source)['rows'].items():
        path = CACHE/(row['sha256']+'.json')
        if digest(path) != row['checksum']:
            raise ValueError('changed fingerprint '+uid)
        samples[uid] = read(path)['frames']
        hashes.add(row['sha256'])
        ids.add(uid)
    for line in (OUT.parent/'registry/sources.jsonl').read_text().splitlines():
        hashes.add(json.loads(line)['sha'])
    fresh = {}
    batch = 'pool' if pool else 'surf'
    dest = OUT/('rescue_'+batch)
    catalog = {r['url']:r for r in read(Path(__file__).with_name('v3_rescue_next_'+batch+'.json'))}
    manifest = dest/'manifest.json'
    snapshot = manifest.read_bytes()
    records = json.loads(snapshot)
    if len({r['url'] for r in records})!=len(records) or any(r['url'] not in catalog for r in records):
        raise ValueError('unknown or repeated catalog entry')
    fingerprints = dest/'fingerprints'
    fingerprints.mkdir(exist_ok=True)
    extractor = digest(Path(__file__).with_name('v3_dvids_overlap.py'))
    if pool:
        prior=read(DEST/'audit.json')
        if prior['manifest']!=digest(DEST/'manifest.json') or prior['attempted']!=prior['catalog']:
            raise ValueError('incomplete surf reference')
        for row in read(DEST/'manifest.json'):
            if row['status']!='pending_review':
                continue
            uid=row['url'].split('/')[4]
            h=row['sha256']
            saved=read(DEST/'fingerprints'/(h+'.json'))
            if saved['source']!=h or saved['extractor']!=extractor or digest(DEST/(uid+'.mp4'))!=h:
                raise ValueError('changed surf reference')
            samples[uid]=saved['frames']
            ids.add(uid)
            hashes.add(h)
    for row in records:
        if row['status'] != 'pending_review':
            continue
        uid = row['url'].split('/')[4]
        video = dest/(uid+'.mp4')
        if (uid in ids or canonical('dvids:'+uid) in groups or row['sha256'] in hashes
                or media(row) != row['media'] or video != ROOT/row['path']
                or row['bytes'] != video.stat().st_size or row['sha256'] != digest(video)
                or row != read(video.with_suffix('.json')) or row['blind'] or row['supervised']
                or any(row[k]!=v for k,v in catalog[row['url']].items())):
            raise ValueError('invalid or duplicated recording '+uid)
        hashes.add(row['sha256'])
        ids.add(uid)
        fp = fingerprints/(row['sha256']+'.json')
        if not fp.exists():
            dump(fp,dict(extractor=extractor,source=row['sha256'],frames=list(sample(video))))
        saved = read(fp)
        if saved['source'] != row['sha256'] or saved['extractor'] != extractor:
            raise ValueError('changed fingerprint extractor')
        samples[uid] = saved['frames']
        fresh[uid] = row
        print(uid,len(samples[uid]),flush=True)
    matches = [m for m in overlaps(samples) if m['uid'] in fresh]
    flagged = {m[k] for m in matches for k in ('uid','other') if m[k] in fresh}
    if pool:
        batches,compilations,reserved=pool_groups(fresh,catalog,reserved_ids,groups)
        flagged.update(compilations)
        flagged.update(reserved)
    flagged=sorted(flagged)
    import hashlib
    report = dict(code=digest(Path(__file__)), reference=digest(source), manifest=hashlib.sha256(snapshot).hexdigest(),
                  catalog=len(catalog), attempted=len(records), verified=len(fresh), supervised=0, blind=0,
                  prior=len(samples)-len(fresh), matches=matches, flagged=flagged,
                  seconds=sum(r['seconds'] for r in fresh.values()), frames=sum(r['frames'] for r in fresh.values()),
                  bytes=sum(r['bytes'] for r in fresh.values()), candidates=[k for k in fresh if k not in flagged])
    if pool:
        report['surf_reference']=digest(DEST/'audit.json')
        report['production_batches']=batches
        report['excluded_compilations']=sorted(compilations)
        report['reserved_batch']=sorted(reserved)
    dump(dest/'audit.json',report)
    print({k:v for k,v in report.items() if k!='matches'},flush=True)
    return report, fresh


def screen(follow,pool=False):
    import v3_next_motion as motion
    dest = OUT/'rescue_pool' if pool else DEST
    output = motion.O/'pretraining'/dest.name
    deadline = time.monotonic()+1800
    while True:
        report, fresh = main(pool)
        def candidates():
            for uid in report['candidates']:
                yield uid,dest/(uid+'.mp4'),fresh[uid]
        if report['candidates']:
            with patch.object(motion,'DEST',output), patch.object(motion,'candidates',candidates):
                motion.run()
        if not follow or report['attempted']==report['catalog']:
            return
        while digest(dest/'manifest.json') == report['manifest']:
            if time.monotonic()>deadline:
                raise TimeoutError('download unfinished, resume with --follow')
            time.sleep(10)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--pool',action='store_true')
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    if args.audit_only:
        main(args.pool)
    else:
        screen(args.follow,args.pool)
