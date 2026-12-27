"""E28. Isolated A re-detection after a unique local person match. No feedback into either baseline."""
from collections import Counter
import math
import time
from pathlib import Path

from v3_infer import O,CFG,read,sha,write,verify,contract,digest
from dual_infer import JointScorer
from drone_rescue.tracking.geometry import Detection,iou


class Search(JointScorer):
    def detect(self,frames):
        # The search area is fixed at request time. For every later frame only A sees the RGB.
        h,w=frames[0].shape[:2]
        a,b,c,d=self.region
        cx,cy=(a+c)*w/2,(b+d)*h/2
        half=max(48,1.5*max((c-a)*w,(d-b)*h))
        x,y=max(0,int(cx-half)),max(0,int(cy-half))
        u,v=min(w,int(cx+half)),min(h,int(cy+half))
        result=[]
        for hits in self._detect_views([im[y:v,x:u] for im in frames]):
            mapped=[]
            for hit in hits:
                l,t,r,bottom=hit.bbox
                box=((x+l*(u-x))/w,(y+t*(v-y))/h,(x+r*(u-x))/w,(y+bottom*(v-y))/h)
                mapped.append(Detection(hit.class_id,box,hit.confidence))
            result.append(mapped)
        return result


def classify(sample,box):
    if any(iou(box,p['box'])>=.30 for p in sample['tracks']):return 'already_tracked'
    if any(iou(box,b)>=.30 for b,_,k in sample['detections'] if k==0):return 'detected_untracked'
    return 'no_detection_overlap'


def main():
    start=time.monotonic()
    cfg=read(CFG)
    p=verify(contract(cfg),'motion')
    src=read(O/'tracking/E19/motion.json')
    if src['checksum']!=digest(src['rows']) or digest(cfg['motion'])!=src['weights']:
        raise ValueError('wrong A input')
    report=read(O/'evaluation/rechecked.json')
    if report['config_sha256']!=digest(cfg):raise ValueError('wrong policy provenance')
    queue=report['recheck']['redetection_queue']
    dst=O/'evaluation/E28.json'
    if dst.exists():raise FileExistsError(dst)
    scorer=Search(p['detector'],p['temporal'],device='cuda:0',confidence=.18,
        tracking_confidence=.06,cooperative=True,imgsz=384,tiled=True,tile_grid=2,
        aerial_weights=p['aerial'],review_weights=p['review'],pose_weights=p['pose'],
        review_scale=3,temporal_weight=.85,vessel_weights=p['vessel'])
    scorer.context_only=True
    scorer.tracking_stage=cfg['tracking']
    tasks=[]
    checked=set()
    for q in queue:
        h=q['video_sha256']
        f=q['frame']
        r,=[s for s in src['rows'] if s['video_sha256']==h and s['start_frame']<=f<s['start_frame']+s['frame_count']]
        if h not in checked:
            if sha(r['video'])!=h:raise ValueError('source changed')
            checked.add(h)
        initial=next(a for a in r['tracking'] if a['frame']==f-r['start_frame'])
        prior=classify(initial,q['roi'])
        record=dict(request=q,prior=prior)
        tasks.append(record)
        if prior=='already_tracked':continue
        stop=min(r['start_frame']+r['frame_count'],f+math.ceil(1.6*r['fps']))
        if stop-f<.3*r['fps']:
            record['outcome']='short_tail'
            continue
        scorer.region=q['roi']
        trace=scorer.score_video(Path(r['video']),start_frame=f,end_frame=stop,sample_hz=10,
                                  max_age=math.floor(.4*r['fps']),batch_size=4,include_boxes=True)
        anchors=[t for t in scorer.trace_tracking[0]['tracks'] if iou(t['box'],q['roi'])>=.30 and not t['ambiguous']]
        if len(anchors)!=1:
            record['outcome']='ambiguous_or_unmatched'
            continue
        track=anchors[0]['track']
        observations=[dict(frame=f+e['frame'],support=e['valid_steps'],verified=e['verified'],
                           motion=e['risk'],box=e['box']) for e in trace['evidence']
                      if e['track']==track and not e['ambiguous']]
        record.update(outcome='motion_history' if observations else 'insufficient_support',observations=observations)
    write(dst,dict(diagnostic_only=True,raw_metrics_unchanged=True,requests=len(tasks),seconds=time.monotonic()-start,
          prior=Counter(r['prior'] for r in tasks),outcomes=Counter(r.get('outcome','existing') for r in tasks),
          queue_sha256=digest(queue),tasks=tasks))
    print(read(dst)['prior'],read(dst)['outcomes'])


if __name__=='__main__':
    main()
