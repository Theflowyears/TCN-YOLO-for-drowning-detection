"""Secondary person search requested by the joint layer. Never feeds A or B tracker."""
from collections import defaultdict, Counter
from pathlib import Path
import cv2
from dual_infer import verify
from drone_rescue.inference.joint import predict_detections
from drone_rescue.tracking.geometry import iou


def recheck(report,items,cfg,device,*,v3=False):
    from ultralytics import YOLO
    detector=YOLO(str(verify(cfg,'motion')['detector']))
    found=total=0
    reasons=Counter()
    tasks=[]
    for row,src in zip(report['rows'],items,strict=True):
        if any(row[k]!=src[k] for k in ('video_sha256','start_frame','end_frame')):
            raise ValueError('wrong source for recheck')
        requests=defaultdict(list)
        persons=defaultdict(list)
        for o in row['graded']['observations']:
            if v3 and o['motion_id'] is not None:
                persons[o['frame']].append(o)
            if o['review_requested']:
                requests[o['frame']].append(o)
        if not requests:
            continue
        cap=cv2.VideoCapture(src['video'])
        try:
            for frame,obs in requests.items():
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,src['start_frame']+frame):
                    raise ValueError('recheck seek failed')
                ok,image=cap.read()
                if not ok:
                    raise ValueError('recheck decode failed')
                h,w=image.shape[:2]
                for o in obs:
                    l,t,r,b=o['box']
                    cx,cy=(l+r)*w/2,(t+b)*h/2
                    half=max(48,1.5*max((r-l)*w,(b-t)*h))
                    x,y=max(0,int(cx-half)),max(0,int(cy-half))
                    u,v=min(w,int(cx+half)),min(h,int(cy+half))
                    crop=image[y:v,x:u]
                    hits,=predict_detections(detector,[crop],confidence=.18,imgsz=384,device=device)
                    scores=[]
                    people=[]
                    for hit in hits:
                        a,b,c,d=hit.bbox
                        box=((x+a*(u-x))/w,(y+b*(v-y))/h,(x+c*(u-x))/w,(y+d*(v-y))/h)
                        if hit.class_id==0:
                            people.append(box)
                        if hit.class_id==0 and iou(o['box'],box)>=.30:
                            scores.append(hit.confidence)
                    o['recheck_confidence']=max(scores,default=0.)
                    if v3:
                        prior=[p['motion_id'] for p in persons[frame] if iou(o['box'],p['box'])>=.3]
                        verdict=('not_found' if not people else 'multiple' if len(people)>1 else
                                 'different_target' if not scores else 'person_confirmed')
                        reasons[verdict]+=1
                        o['recheck']=dict(verdict=verdict, boxes=people, prior_ids=prior,
                                          prior='A_overlap' if prior else 'A_no_overlap')
                        if verdict=='person_confirmed' and not prior:
                            tasks.append(dict(video_sha256=src['video_sha256'],frame=src['start_frame']+frame,
                                              roi=people[0],new_motion_history=True))
                    found+=bool(scores)
                    total+=1
        finally:
            cap.release()
    report['recheck']=dict(requests=total,person_matches=found)
    if v3:
        report['recheck'].update(verdicts=dict(reasons),redetection_queue=tasks)
    return report


if __name__=='__main__':
    from dual_infer import O,read,inputs
    import json
    report=read(O/'review.json')
    cfg=read('configs/dual_v2.json')
    items=inputs(read(O/'motion.jsonl.cache')['rows'])
    recheck(report,items,cfg,'cpu')
    with (O/'rechecked.json').open('x') as f:
        json.dump(report,f,allow_nan=False)
    print(report['recheck'])
