"""Resume isolated DVIDS rescue candidates with a shared 2.2 GB payload budget."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch

from v3_sources_dvids import OUT, ROOT, media, segment, fetch, previous_ids, dump
from v3_split import protected, canonical

DEST=OUT/'rescue_next'


def run(folder, catalog, budget):
    folder.mkdir(parents=True,exist_ok=True)
    groups,hashes,ids=protected()
    ids.update(previous_ids(ROOT/'data/external'))
    for d in [DEST, DEST/'recent', *OUT.glob('dvids*'), *OUT.glob('rescue_*')]:
        if d==folder:continue
        for p in d.glob('*.mp4'):
            ids.add(p.stem)
            hashes.add(json.loads(p.with_suffix('.json').read_text())['sha256'])
    hashes.update(json.loads(x)['sha'] for x in (OUT.parent/'registry/sources.jsonl').read_text().splitlines())
    manifest=folder/'manifest.json'
    prior=json.loads(manifest.read_text(encoding='utf8')) if manifest.exists() else []
    blocked={r['url']:r for r in prior if r['status']=='blocked'}
    rows=[]
    for item in sorted(catalog,key=lambda x:x['length']):
        uid=item['url'].split('/')[4]
        try:
            if uid in ids or canonical('dvids:'+uid) in groups:raise ValueError('known or reserved')
            ids.add(uid)
            previous=blocked.get(item['url'])
            if previous and all(previous.get(k)==v for k,v in item.items()):
                rows.append(previous)
                continue
            if not (folder/(uid+'.json')).exists():
                size=segment(media(item),0,99)[1]
                used=sum(p.stat().st_size for p in folder.iterdir() if p.suffix in ('.mp4','.part') and p.stem!=uid)
                if size+used>budget:raise ValueError('budget')
            row=fetch(item,folder)
            if row['sha256'] in hashes:raise ValueError('duplicate or reserved')
            if any(row[k]!=v for k,v in item.items()):raise ValueError('changed metadata')
            hashes.add(row['sha256'])
        except (OSError, ValueError) as exc:
            row=dict(**item,status='blocked',error=str(exc)[:160])
        rows.append(row)
        print(uid,row.get('frames',row.get('error')),flush=True)
        if len(rows)>len(prior):
            dump(manifest,rows)
    dump(manifest,rows)
    valid=[r for r in rows if r['status']=='pending_review']
    report=dict(unique=len(valid),attempted=len(rows),supervised=0,blind=0,
                **{k:sum(r[k] for r in valid) for k in ('frames','bytes','seconds')})
    dump(folder/'report.json',report)
    print(report)


def main(recent=False, *, surf=False, pool_batch=False):
    folder=DEST/'recent' if recent else DEST
    name='v3_rescue_next_more.json' if recent else 'v3_rescue_next.json'
    if surf:
        folder=OUT/'rescue_surf'
        name='v3_rescue_next_surf.json'
    if pool_batch:
        folder=OUT/'rescue_pool'
        name='v3_rescue_next_pool.json'
    catalog=json.loads(Path(__file__).with_name(name).read_text(encoding='utf-8-sig'))
    with ThreadPoolExecutor(5) as pool:
        def chunked(url,start,stop,total=None,tag=None):
            if total is None:return segment(url,start,stop)
            stride=2<<20
            def chunk(i):
                return segment(url,i,min(i+stride-1,stop),total,tag)[0]
            return b''.join(pool.map(chunk,range(start,stop+1,stride))),total,tag
        with patch('v3_sources_dvids.segment',chunked):
            run(folder,catalog,6_000_000_000 if pool_batch else 4_000_000_000 if surf else 400_000_000 if recent else 1_800_000_000)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--surf',action='store_true')
    group.add_argument('--pool',action='store_true')
    args=parser.parse_args()
    main(surf=args.surf,pool_batch=args.pool)

