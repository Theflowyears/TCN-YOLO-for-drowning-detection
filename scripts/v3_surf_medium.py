"""Only replace the generic COCO detector. Preserve K5, sampling and frozen context model."""
from collections import Counter
import time
import cv2
import torch
from v3_surf_audit import DEST as SOURCE,read,ROOT,CACHE,canonical,protected
from v3_next_motion import O,sha,extract,water,validate,predict,cache_key,dump
from v3_mob_detect import PIN,WEIGHT

BASE=O/'pretraining/rescue_surf'
DEST=O/'pretraining/rescue_surf_medium'


def frames(windows,context):
    validate(context,windows)
    return {f for w,c in zip(windows,context,strict=True) if c['context']=='consistent_water' for f in w['frames']}


def compare(old,new):
    return dict(retained=len(old&new),added=len(new-old),lost=len(old-new),union=len(old|new))


def original(row):
    uid=row['uid']
    p=BASE/(uid+'.pt')
    c=BASE/(uid+'.json')
    if sha(p)!=row['digest'] or sha(c)!=row['context_digest']:
        raise ValueError('changed control')
    ctx=read(c)
    if ctx['key']!=cache_key({k:v for k,v in row.items() if k not in ('counts','context_digest')}):
        raise ValueError('wrong context version')
    data=torch.load(p,weights_only=True)
    if data['key'][1][1]!='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef':
        raise ValueError('different baseline detector')
    ws=sorted(data['windows'],key=lambda w:w['frames'][0])
    return frames(ws,ctx['rows']),data['key']


def main():
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    audit=read(SOURCE/'audit.json')
    base=read(BASE/'report.json')
    if (audit['manifest']!=sha(SOURCE/'manifest.json') or audit['reference']!=sha(CACHE/'report.json')
        or audit['attempted']!=audit['catalog'] or set(audit['flagged'])&set(audit['candidates'])
        or audit['candidates']!=[r['uid'] for r in base['rows']] or sha(WEIGHT)!=PIN):
        raise ValueError('inconsistent cohort')
    groups,hashes,ids=protected()
    deps=[sha(p) for p in ('scripts/v3_next_motion.py',WEIGHT,'scripts/v3_dvids_motion.py','scripts/v3_pair.py',
          'src/drone_rescue/tracking/v3.py','src/drone_rescue/temporal/motion.py','src/drone_rescue/temporal/kinematics.py')]
    report=dict(diagnostic_only=True,approved_frames=0,blind=0,model=PIN,control=sha(BASE/'report.json'),
                audit=sha(SOURCE/'audit.json'),code=sha(__file__),expected=len(base['rows']))
    detector=YOLO(WEIGHT)
    encode=None
    seen=set()
    records=[]
    counts=Counter()
    changes=Counter()
    for row in base['rows']:
        uid=row['uid']
        meta=SOURCE/(uid+'.json')
        item=read(meta)
        path=SOURCE/(uid+'.mp4')
        h=row['sha256']
        if (uid in ids or h in hashes or h in seen or canonical('dvids:'+uid) in groups
            or sha(meta)!=row['metadata'] or sha(path)!=h or item['sha256']!=h or not item['rights']
            or ROOT/item['path']!=path or item['status']!='pending_review'):
            raise ValueError('invalid source')
        seen.add(h)
        old,baseline=original(row)
        if baseline[0]!=sha(meta) or baseline[1][2:]!=deps[2:]:
            raise ValueError('changed pipeline')
        key=dict(source=h,metadata=sha(meta),dependencies=deps,code=report['code'])
        target=DEST/(uid+'.pt')
        if not target.exists():
            start=time.monotonic()
            result=extract(item,detector,key,device=0 if torch.cuda.is_available() else 'cpu')
            result['seconds']=time.monotonic()-start
            torch.save(result,target.with_suffix('.tmp'))
            target.with_suffix('.tmp').rename(target)
        data=torch.load(target,weights_only=True)
        if data['key']!=key or not data['diagnostic_only']:
            raise ValueError('stale pair')
        windows=sorted(data['windows'],key=lambda w:w['frames'][0])
        c=target.with_suffix('.json')
        context_key=cache_key(dict(uid=uid,digest=sha(target)))
        if not c.exists():
            if windows and encode is None:
                encode=water.encoder()
            evidence=predict(path,windows,encode) if windows else []
            dump(c,dict(key=context_key,rows=evidence))
        ctx=read(c)
        if ctx['key']!=context_key:
            raise ValueError('stale context')
        new=frames(windows,ctx['rows'])
        change=compare(old,new)
        changes.update(change)
        counts.update(r['context'] for r in ctx['rows'])
        records.append(dict(uid=uid,sha256=h,seconds=data['seconds'],digest=sha(target),context=sha(c),
                            old=len(old),new=len(new),change=change,windows=len(windows)))
        summary=dict(**report,counts=counts,changes=changes,rows=records,clips=len(records),
                     screened_water_frames=sum(r['new'] for r in records),unique_frames=16*sum(counts.values()))
        dump(DEST/'progress.json',summary)
        print(uid,len(records),len(windows),len(old),len(new),flush=True)
    if sum(r['old'] for r in records)!=base['screened_water_frames']:
        raise ValueError('control coverage changed')
    dump(DEST/'report.json',summary)
    print(counts,changes)


if __name__=='__main__':
    main()
