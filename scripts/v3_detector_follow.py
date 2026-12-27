"""Follow detector scores through K5 and motion-window eligibility, no inferred behavior labels."""
from collections import Counter
from pathlib import Path
import time
import cv2
import torch
from v3_mob_resolution import middle,predict,aggregate
from v3_mob_pairs import window
from v3_mob_detect import plans
from v3_detector_head import OUT, PINS, YOLO, read, sha, dump, recording


def cohort(manifest):
    train={recording(r['clip']) for r in manifest['rows'] if r['split']=='train'}
    used={(r['source'],r['frame']) for r in manifest['rows']}
    for path,pack,rows,_,digest in plans():
        rec=recording(path.stem)
        if rec%5:continue
        if rec in train:raise ValueError('training recording')
        w,frames=middle(path,pack,rows)
        if not w:continue
        if any((pack['sha256'],i) in used for i in w['frames']):raise ValueError('reused keyframe')
        yield path.stem,pack,rows,digest,w,frames


def run(pilot=False):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    parent=None if pilot else read(OUT/'report.json')
    manifest=read(OUT/'manifest.json')
    if (read(OUT/'plan.json')['manifest']!=sha(OUT/'manifest.json') or
        (parent and (parent['plan']!=sha(OUT/'plan.json') or not parent['diagnostic_only']))):
        raise ValueError('wrong detector experiment')
    directory=OUT/'tracking'
    directory.mkdir(exist_ok=True)
    key=dict(parent=sha(OUT/'plan.json'),code=sha(__file__),diagnostic_only=True,approved_frames=0,blind=0,
        deps={name:sha(name) for name in ('scripts/v3_mob_pairs.py','scripts/v3_mob_resolution.py',
        'scripts/v3_detector_head.py','scripts/v3_mob_detect.py','src/drone_rescue/tracking/v3.py')},
        selection='middle publisher window per nonempty recording cut with recording number divisible by five',
        gate='both detectors increase paired windows with no extra ID switches, fragments or unmatched tracks')
    plan=directory/'plan.json'
    if plan.exists() and read(plan)!=key:raise ValueError('stale replay')
    dump(plan,key)
    clips=list(cohort(manifest))
    if not clips:raise ValueError('empty cohort')
    records=[dict(clip=name,source=pack['sha256'],index=index,frames=w['frames'],track=w['track'],runs={})
             for name,pack,_,index,w,_ in clips]
    scores={}
    for name,pin in PINS.items():
        if pilot and name!='yolo26m':continue
        trained=read(OUT/name/'after.json')['params']['weights']
        if parent and trained!=parent['results'][name]['arms']['after']['weights']:
            raise ValueError('changed training result')
        for arm,path,expected in [('before',Path('weights/pretrained')/(name+'_person1c.pt'),pin),
                                  ('after',OUT/name/'diagnostic.pt',trained)]:
            if sha(path)!=expected:raise ValueError('wrong weights')
            uid=name+'_'+arm
            cache=directory/(uid+'.json')
            model=None if cache.exists() else YOLO(path)
            cached=read(cache) if cache.exists() else {}
            if cached and (cached['plan']!=sha(plan) or cached['weights']!=expected):
                raise ValueError('changed inference cache')
            predictions={}
            for r,(_,pack,rows,_,w,frames) in zip(records,clips,strict=True):
                start=time.monotonic()
                det=cached['predictions'][r['clip']] if cached else predict(model,frames,768)
                predictions[r['clip']]=det
                data=window(w,rows,[(*f,d) for f,d in zip(frames,det,strict=True)],pack['fps'])
                track=data['K5']
                r['runs'][uid]=dict(reason=track['reason'],counts=track['counts'],raw=data['raw'],
                    detections=det,tracks=track['tracks'],seconds=time.monotonic()-start)
            if not cached:dump(cache,dict(plan=sha(plan),weights=expected,predictions=predictions))
            scores[uid]=aggregate(records,uid)
            print(uid,scores[uid],flush=True)
            del model
            torch.cuda.empty_cache()
    if pilot:return
    passed=True
    for n in PINS:
        a,b=(scores[n+'_'+s] for s in ('before','after'))
        passed &= (b['states']['paired']>a['states']['paired'] and
                   all(b[k]<=a[k] for k in ('idsw','fragments','unmatched')))
    dump(directory/'report.json',dict(plan=sha(plan),scores=scores,clips=records,passed=passed,
         diagnostic_only=True,approved_frames=0,blind=0))


if __name__=='__main__':
    import sys
    run('--pilot' in sys.argv)
