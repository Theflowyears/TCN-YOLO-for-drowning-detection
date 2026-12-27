"""Incremental CPU K5 extraction from the additional DVIDS queue. Diagnostic only."""
import argparse
from collections import Counter
import json
import time
import cv2
import torch
from v3_sources_dvids import CAT,D,media,previous_ids
from v3_sources import dump
from v3_dvids_motion import O,ROOT,sha,read,WEIGHT,extract
from v3_split import protected,canonical

SOURCE=D.parent/'dvids_extra'
DEST=O/'pretraining/dvids_extra'
CATALOG=CAT.with_name('v3_dvids_extra.json')
# Three records list location only in the original DVIDS page heading.
HEADING={'961335':'CAMP HANSEN, OKINAWA, JAPAN','987403':'OREGON, UNITED STATES',
         '427009':'COLUMBIA, SOUTH CAROLINA, UNITED STATES'}


def location(item):
    return item.get('location') or HEADING.get(item['url'].split('/')[4])


def check(item,row,ids,hashes,groups):
    uid=item['url'].split('/')[4]
    if (uid in ids or row['sha256'] in hashes or canonical('dvids:'+uid) in groups or
        row['media']!=media(item) or row['status']!='pending_review' or
        any(row[k]!=v for k,v in item.items()) or
        ROOT/row['path']!=SOURCE/(uid+'.mp4') or not item.get('taken') or not location(item)):
        raise ValueError('reserved, duplicate or incomplete origin')


def run(follow):
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    DEST.mkdir(exist_ok=True,parents=True)
    groups,hashes,ids=protected()
    ids.update(previous_ids(ROOT/'data/external')|previous_ids(D))
    hashes.update(json.loads(x)['sha'] for x in (O/'registry/sources.jsonl').read_text().splitlines())
    hashes.update(read(p.with_suffix('.json'))['sha256'] for p in D.glob('*.mp4') if p.with_suffix('.json').exists())
    deps=[sha(p) for p in (__file__,WEIGHT,'scripts/v3_dvids_motion.py','scripts/v3_pair.py',
          'src/drone_rescue/tracking/v3.py','src/drone_rescue/temporal/motion.py','src/drone_rescue/temporal/kinematics.py')]
    if deps[1]!='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef':raise ValueError('detector changed')
    model=YOLO(WEIGHT)
    catalog=sorted(read(CATALOG),key=lambda item:item['length'])
    seen=set()
    rows=[]
    errors={}
    last=time.monotonic()
    while True:
        finished=(SOURCE/'manifest.json').exists()
        for item in catalog:
            uid=item['url'].split('/')[4]
            p=SOURCE/(uid+'.json')
            if not p.exists() or uid in seen:continue
            seen.add(uid)
            try:
                row=read(p)
                check(item,row,ids,hashes,groups)
                if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('source changed')
                hashes.add(row['sha256'])
                out=DEST/(uid+'.pt')
                key=(sha(p),deps)
                if not out.exists():
                    pack=extract(row,model,key,device='cpu')
                    torch.save(pack,out.with_suffix('.tmp'))
                    out.with_suffix('.tmp').replace(out)
                pack=torch.load(out,weights_only=True)
                if pack['key']!=key:raise ValueError('stale features')
                ws=pack['windows']
                if len({f for w in ws for f in w['frames']})!=16*len(ws):raise ValueError('overlapping windows')
                rows.append(dict(uid=uid,sha256=row['sha256'],digest=sha(out),metadata=sha(p),windows=len(ws),
                            raw_frames=row['frames'],views=Counter(w['view'] for w in ws),taken=item['taken'],location=location(item)))
                print(uid,len(ws),flush=True)
            except (ValueError,cv2.error) as exc:
                errors[uid]=str(exc)
                print(uid,errors[uid],flush=True)
            last=time.monotonic()
            dump(DEST/'report.json',dict(diagnostic_only=True,supervised=0,blind=0,clips=len(rows),rows=rows,
                 raw_frames=sum(r['raw_frames'] for r in rows),unique_frames=16*sum(r['windows'] for r in rows),errors=errors))
        if finished or not follow or time.monotonic()-last>1800:break
        time.sleep(15)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--follow',action='store_true')
    run(ap.parse_args().follow)
