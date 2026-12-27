"""Verify completed rescue clips across both download queues without touching active downloads."""
from v3_rescue_next import DEST, ROOT, OUT, json, protected, canonical, media
from v3_sources import digest,dump


def main():
    groups,hashes,ids=protected()
    for d in [ROOT/'data/external', *OUT.glob('dvids*')]:
        for p in d.rglob('*.mp4'):
            ids.add(p.stem.split('.')[0])
            if d.parent==OUT:
                hashes.add(json.loads(p.with_suffix('.json').read_text())['sha256'])
    hashes.update(json.loads(x)['sha'] for x in (OUT.parent/'registry/sources.jsonl').read_text().splitlines())
    valid=[]
    for folder in [DEST,DEST/'recent']:
        manifest=folder/'manifest.json'
        if not manifest.exists():continue
        for r in json.loads(manifest.read_text()):
            if r['status']!='pending_review':continue
            uid=r['url'].split('/')[4]
            p=folder/(uid+'.mp4')
            if (uid in ids or canonical('dvids:'+uid) in groups or r['sha256'] in hashes
                or media(r)!=r['media'] or p!=ROOT/r['path'] or p.stat().st_size!=r['bytes']
                or r['supervised'] or r['blind'] or digest(p)!=r['sha256']
                or json.loads(p.with_suffix('.json').read_text())!=r):
                raise ValueError('duplicate, protected or invalid source '+uid)
            ids.add(uid)
            hashes.add(r['sha256'])
            valid.append(r)
    counts=dict(unique=len(valid),supervised=0,blind=0,
                **{k:sum(r[k] for r in valid) for k in ('frames','bytes','seconds')})
    print(counts)
    dump(DEST/'verified_inventory.json',dict(**counts,rows=valid))


if __name__=='__main__':main()
