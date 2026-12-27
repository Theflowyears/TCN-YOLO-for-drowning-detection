"""Incrementally screen the additional rescue intake. No target role is inferred."""
from collections import Counter
import json
import cv2
import torch
from v3_dvids_motion import extract, O, ROOT, sha, read, WEIGHT
from v3_extra_water import water, predict, validate, cache_key
from v3_sources import dump
from v3_sources_dvids import media, previous_ids, CAT, D
from v3_split import protected, canonical

SOURCE = D.parent/'rescue_next'
DEST = O/'pretraining/rescue_next'


def candidates():
    groups, hashes, ids = protected()
    ids.update(previous_ids(ROOT/'data/external'))
    for folder in (D, D.parent/'dvids_extra'):
        for p in folder.glob('*.mp4'):
            ids.add(p.stem)
            hashes.add(read(p.with_suffix('.json'))['sha256'])
    hashes.update(json.loads(x)['sha'] for x in (O/'registry/sources.jsonl').read_text().splitlines())
    for folder, suffix in ((SOURCE,''),(SOURCE/'recent','_more')):
        if not (folder/'manifest.json').is_file():
            continue
        catalog = {r['url']:r for r in read(CAT.with_name('v3_rescue_next'+suffix+'.json'))}
        for row in read(folder/'manifest.json'):
            if row['status'] != 'pending_review':
                continue
            item = catalog[row['url']]
            uid = item['url'].split('/')[4]
            path = folder/(uid+'.mp4')
            if (any(row[k]!=v for k,v in item.items()) or row['media']!=media(item)
                or ROOT/row['path']!=path or read(path.with_suffix('.json'))!=row
                or uid in ids or canonical('dvids:'+uid) in groups or row['sha256'] in hashes
                or sha(path)!=row['sha256']):
                raise ValueError('duplicate, reserved or changed recording '+uid)
            hashes.add(row['sha256'])
            ids.add(uid)
            yield uid, path, row


def run():
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True,parents=True)
    deps = [sha(p) for p in (__file__,WEIGHT,'scripts/v3_dvids_motion.py','scripts/v3_pair.py',
            'src/drone_rescue/tracking/v3.py','src/drone_rescue/temporal/motion.py','src/drone_rescue/temporal/kinematics.py')]
    if deps[1]!='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef':
        raise ValueError('unexpected detector')
    detector = encode = None
    records = []
    total = Counter()
    for uid,path,row in candidates():
        output = DEST/(uid+'.pt')
        key = (sha(path.with_suffix('.json')),deps)
        if not output.exists():
            if detector is None:
                detector = YOLO(WEIGHT)
            data = extract(row,detector,key,device=0 if torch.cuda.is_available() else 'cpu')
            torch.save(data,output.with_suffix('.tmp'))
            output.with_suffix('.tmp').rename(output)
        data = torch.load(output,weights_only=True)
        if data['key']!=key or not data['diagnostic_only']:
            raise ValueError('stale motion')
        windows = sorted(data['windows'],key=lambda w:w['frames'][0])
        item = dict(uid=uid,sha256=row['sha256'],metadata=key[0],digest=sha(output),windows=len(windows),
                    taken=row['taken'],location=row.get('location'),raw_frames=row['frames'])
        cache = output.with_suffix('.json')
        if not cache.exists():
            if windows and encode is None:
                encode = water.encoder()
            rows = predict(path,windows,encode) if windows else []
            validate(rows,windows)
            dump(cache,dict(key=cache_key(item),rows=rows))
        ctx = read(cache)
        if ctx['key']!=cache_key(item):
            raise ValueError('stale screen')
        validate(ctx['rows'],windows)
        counts = Counter(r['context'] for r in ctx['rows'])
        total.update(counts)
        records.append(dict(**item,counts=counts,context_digest=sha(cache)))
        print(uid,len(windows),counts,flush=True)
        dump(DEST/'report.json',dict(diagnostic_only=True,supervised=0,blind=0,clips=len(records),
             unique_frames=16*sum(total.values()),screened_water_frames=16*total['consistent_water'],
             counts=total,rows=records))


if __name__=='__main__':
    run()
