"""One change on the frozen MOT pilot: 960 vs 640, same 2x2 tiling and K5."""
from collections import Counter
from unittest.mock import patch
import torch
import cv2
import v3_mot_tracking as base
from v3_mot_tracking import annotations,plan,DEST,OUT,ROOT,CFG,sha,read,dump,detect,evaluate,summary,predict_detections
from v3_mot_verify import assignment

FOLDER=OUT/'resolution960'


def large(detector,images,*,imgsz,**opts):
    if imgsz!=640:raise ValueError('changed baseline')
    return predict_detections(detector,images,imgsz=960,**opts)


def transition(clip,control,trial):
    counts=Counter()
    for f,a,b in zip(clip['frames'][::3],control,trial,strict=True):
        if a['id']!=b['id'] or a['id']!=f['id']:raise ValueError('wrong frame')
        old,new=[assignment(f['people'],r['detections']) for r in (a,b)]
        for k,(x,y,u,v) in f['people'].items():
            size=max((u-x)*f['size'][0],(v-y)*f['size'][1])
            bucket='tiny' if size<32 else 'small' if size<96 else 'large'
            state=('retained' if k in old else 'gained') if k in new else ('lost' if k in old else 'missed')
            counts[bucket+'_'+state]+=1
    return counts


def run():
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    FOLDER.mkdir(exist_ok=True)
    pilot=plan(annotations())
    report=read(OUT/'report.json')
    cfg=read(CFG)
    if (read(OUT/'verified.json')['source']!=sha(OUT/'report.json')
        or report['manifest']!=sha(DEST/'pilot.json') or len(report['clips'])!=len(pilot['clips'])):
        raise ValueError('missing verified control')
    records=[]
    for branch in ('motion','semantic'):
        model=None
        weight=cfg[branch]['detector']
        if sha(weight['path'])!=weight['sha256']:raise ValueError('wrong detector')
        for clip in pilot['clips']:
            uid=str(clip['video'])
            path=OUT/f'{uid}_{branch}.json'
            meta=report['clips'][uid]['arms'][branch]
            original=read(path)
            key=original['key']
            if (sha(path)!=meta['digest'] or key['code'][0]!=sha(base.__file__)
                or weight['sha256']!=key['detector'] or key['device']!='cuda:0'
                or any(sha(DEST/'frames'/f'{k}.jpg')!=v for k,v in key['files'].items())):
                raise ValueError('control drift')
            frozen=dict(control=sha(path),code=sha(__file__),profile=key,diagnostic_only=True,imgsz=960)
            dest=FOLDER/path.name
            if not dest.exists():
                if model is None:model=YOLO(weight['path'])
                with patch.object(base,'predict_detections',large):
                    rows=detect(model,clip['frames'][::3],key['device'])
                dump(dest,dict(key=frozen,rows=rows,counts=evaluate(clip,rows)))
            result=read(dest)
            if result['key']!=frozen:raise ValueError('stale predictions')
            changes=transition(clip,original['rows'],result['rows'])
            records.append(dict(branch=branch,uid=uid,digest=sha(dest),changes=changes,
                                old=original['counts']['K5'],new=result['counts']['K5']))
            print(branch,uid,changes,flush=True)
            dump(FOLDER/'progress.json',dict(source=sha(OUT/'report.json'),code=sha(__file__),
                diagnostic_only=True,approved_frames=0,blind=0,rows=records))
        del model
        torch.cuda.empty_cache()
    print('finished',len(records))


if __name__=='__main__':
    run()
