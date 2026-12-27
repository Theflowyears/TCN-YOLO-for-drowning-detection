"""Ablate inference geometry on the same publisher windows, never selecting on these clips."""
import gc
import time
from pathlib import Path
import cv2
import torch
from v3_detector_follow import OUT, cohort, read, sha, dump, PINS, YOLO, window, aggregate
from v3_detector_transitions import transitions
from drone_rescue.inference.joint import predict_tiled,predict_detections,merge_person_proposals
from drone_rescue.tracking.geometry import Detection

DIR=OUT/'geometry'
CFG=Path('configs/dual_v3.json')
BASE=OUT/'tracking/report.json'


def row(index,t,boxes):
    return dict(frame=index,time=t,detections=[dict(box=list(d.bbox),confidence=d.confidence) for d in boxes])


def merged(frame):
    items=[Detection(0,tuple(d['box']),d['confidence']) for d in frame['detections']]
    return row(frame['frame'],frame['time'],merge_person_proposals(items,[]))


def tiled(net,frames):
    full=[]
    combined=[]
    for index,t,im in frames:
        def views(images):
            output=predict_detections(net,images,confidence=.06,imgsz=640,device='cuda:0')
            if len(output)!=5 or any(d.class_id!=0 for batch in output for d in batch):
                raise ValueError('invalid tile output')
            full.append(row(index,t,output[0]))
            return output
        det,=predict_tiled(views,[im],grid=2)
        combined.append(row(index,t,det))
    return dict(full640=full,merged640=list(map(merged,full)),tiled640=combined)


def align(clip,key,old):
    name,pack,rows,digest,w,frames=clip
    if (old['clip']!=name or old['frames']!=w['frames'] or old['index']!=digest
            or old['source']!=pack['sha256'] or old['track']!=w['track']):
        raise ValueError('publisher window mismatch')
    return old['runs'][key]['detections']


def replay(clip,det):
    name,pack,rows,digest,w,frames=clip
    raw=window(w,rows,[(*f,d) for f,d in zip(frames,det,strict=True)],pack['fps'])
    k=raw['K5']
    result=dict(reason=k['reason'],tracks=k['tracks'],counts=k['counts'],raw=raw['raw'],detections=det)
    counts,events=transitions(result,w['boxes'])
    result.update(transitions=counts,events=events)
    return result


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    DIR.mkdir(exist_ok=True)
    cfg=read(CFG)
    ref=read(BASE)
    train=read(OUT/'report.json')
    track=read(BASE.with_name('plan.json'))
    if (cfg['tracking']!='K5' or cfg['features']!='motion32_mask_v3' or
        ref['plan']!=sha(BASE.with_name('plan.json')) or track['parent']!=train['plan'] or
        train['plan']!=sha(OUT/'plan.json') or read(OUT/'plan.json')['manifest']!=sha(OUT/'manifest.json')
        or any(sha(p)!=v for p,v in track['deps'].items())):
        raise ValueError('changed control')
    plan=DIR/'plan.json'
    key=dict(parent=sha(BASE),detectors=sha(OUT/'report.json'),cfg=sha(CFG),code=sha(__file__),
             deps={p:sha(p) for p in ['scripts/v3_detector_follow.py','scripts/v3_detector_transitions.py',
                 'scripts/dual_infer.py','src/drone_rescue/inference/joint.py']},
             variable='replay full768 -> merged768 -> merged640 -> tiled640, matched full640 side control',
             hypothesis='omitting the existing proposal merge inflates competition and fragmentation',
             limitation='same-day diagnostic, V2-exposed videos, annotated positions only',
             diagnostic_only=True,approved_frames=0,blind=0)
    if plan.exists() and read(plan)!=key:raise ValueError('stale experiment')
    dump(plan,key)
    clips=list(cohort(read(OUT/'manifest.json')))
    if len(clips)!=7:raise ValueError('wrong replay size')
    scores={}
    files={}
    for name,branch in [('yolo26m','motion'),('yolov8m','semantic')]:
        current=cfg[branch]['detector']
        for arm,path,digest in [('after',OUT/name/'diagnostic.pt',train['results'][name]['arms']['after']['weights']),
                       ('current',Path(current['path']),current['sha256']),
                       ('before',Path('weights/pretrained')/(name+'_person1c.pt'),PINS[name])]:
            mode=name+'_'+arm
            if sha(path)!=digest:raise ValueError('weights changed')
            net=None
            records=[]
            for clip,old in zip(clips,ref['clips'],strict=True):
                uid=clip[0]
                out=DIR/f'{mode}_{uid}.json'
                identity=dict(plan=sha(plan),weights=digest,mode=mode,clip=uid)
                if not out.exists():
                    if net is None:
                        torch.cuda.reset_peak_memory_stats()
                        net=YOLO(path)
                    start=time.monotonic()
                    inputs=tiled(net,clip[-1])
                    if arm!='current':
                        original=align(clip,mode,old)
                        inputs.update(full768=original,merged768=list(map(merged,original)))
                    results={k:replay(clip,v) for k,v in inputs.items()}
                    if arm!='current' and any(results['full768'][k]!=old['runs'][mode][k]
                                             for k in ('reason','tracks','counts','raw')):
                        raise ValueError('K5 did not reproduce')
                    dump(out,dict(key=identity,runs=results,seconds=time.monotonic()-start,
                                  peak_bytes=torch.cuda.max_memory_allocated()))
                data=read(out)
                if data['key']!=identity:raise ValueError('wrong predictions')
                files[out.name]=sha(out)
                records.append(data)
            scores[mode]={k:aggregate(records,k) for k in records[0]['runs']}
            print(mode,[(k,v['hits'],v['idsw'],v['fragments'],v['unmatched'],v['states']['paired'])
                        for k,v in scores[mode].items()],flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()
    dump(DIR/'report.json',dict(plan=sha(plan),scores=scores,files=files,
         diagnostic_only=True,approved_frames=0,blind=0,selected=False))


if __name__=='__main__':
    run()
