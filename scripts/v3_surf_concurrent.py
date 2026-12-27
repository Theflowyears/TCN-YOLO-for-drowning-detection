"""Replay one common detector, preserving concurrent histories. Not an IDF1 benchmark."""
from collections import defaultdict,Counter
import cv2
from v3_surf_person import BASE,DEST,OUT,ROOT,sha,load,boxes,support,iou,read,dump,torch
from v3_surf_medium import SOURCE
from drone_rescue.tracking.v3 import V3TrackManager
from drone_rescue.tracking.geometry import Detection
from v3_dvids_motion import window,motion_patch


class Windows:
    def __init__(self,separate):
        self.separate=separate
        self.pending=defaultdict(list)
        self.windows=[]

    def step(self,frame,t,live,cut=False):
        if cut:self.pending.clear()
        for k in set(self.pending)-live.keys():
            del self.pending[k]
        for k,(box,patch) in live.items():
            self.pending[k].append((frame,box,patch,t))
        for k in sorted(self.pending):
            if len(self.pending[k])!=16:continue
            w=window(self.pending[k])
            self.pending[k].clear()
            if w is None:continue
            self.windows.append(dict(**w,track=k))
            if not self.separate:
                self.pending.clear()
                break

    def summary(self):
        frames=Counter(f for w in self.windows for f in w['frames'])
        return dict(windows=len(self.windows),unique_frames=len(frames),
                    concurrent_frames=sum(n>1 for n in frames.values()),
                    tracks=len({w['track'] for w in self.windows}))


def replay(path,fps,people):
    # Cached boxes have no score. Use unit confidence in both arms and restart at every gap.
    arms=[Windows(False),Windows(True)]
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    last=None
    previous=None
    try:
        for f in range(max(map(int,people))+1):
            if not cap.grab():raise ValueError('truncated clip')
            if str(f) not in people:continue
            ok,im=cap.retrieve()
            if not ok:raise ValueError('decode failed')
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if abs(t-f/fps)>.05:raise ValueError('clock drift')
            thumb=cv2.cvtColor(cv2.resize(im,(48,32)),cv2.COLOR_BGR2GRAY)
            cut=last is None or not .05<=t-last<=.15 or cv2.absdiff(previous,thumb).mean()>32
            if cut:tracker=V3TrackManager(fps,'K5')
            last,previous=t,thumb
            detections=[Detection(0,tuple(box),1.) for box in people[str(f)]]
            tracks=tracker.update(detections,f,timestamp=t,frame=im)
            live={}
            for tr in tracks:
                if tr.ambiguous or tr.last_index!=f:continue
                if sum(iou(tr.bbox,d.bbox)>.30 for d in detections)!=1:continue
                patch=motion_patch(im,tr.bbox)
                if patch is not None:live[tr.track_id]=(tr.bbox,patch)
            for arm in arms:arm.step(f,t,live,cut)
    finally:cap.release()
    return [arm.summary() for arm in arms]


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    report=read(OUT/'report.json')
    if report['source']!=sha(DEST/'report.json') or report['code']!=sha(ROOT/'scripts/v3_surf_person.py'):
        raise ValueError('invalid audit')
    metadata={r['uid']:r for r in read(BASE/'report.json')['rows']}
    medium={r['uid']:r for r in read(DEST/'report.json')['rows']}
    rows=[]
    for row in report['rows']:
        uid=row['uid']
        cache=OUT/(uid+'.json')
        video=SOURCE/(uid+'.mp4')
        if sha(cache)!=row['cache'] or sha(video)!=metadata[uid]['sha256'] or sha(video.with_suffix('.json'))!=metadata[uid]['metadata']:
            raise ValueError('stale video or evidence')
        people=read(cache)['people']
        a=boxes(load(BASE,metadata[uid]))
        b=boxes(load(DEST,medium[uid]))
        conflicts={}
        for f in sorted(a.keys()&b.keys()):
            x,y=[support(d[f],people[str(f)]) for d in (a,b)]
            if x is not None and y is not None and x!=y:conflicts[f]='distinct_boxes'
            elif iou(a[f],b[f])<.30:conflicts[f]='unresolved'
        old,new=replay(video,read(video.with_suffix('.json'))['fps'],people)
        print(uid,Counter(conflicts.values()),old,new,flush=True)
        rows.append(dict(uid=uid,old=old,new=new,shared=len(a.keys()&b.keys()),conflicts=conflicts))
    dump(OUT/'concurrent.json',dict(source=sha(OUT/'report.json'),code=sha(__file__),rows=rows,
         diagnostic_only=True,approved_frames=0,blind=0,limitation='Selected frames, unit detector confidence, no identity truth.'))


if __name__=='__main__':
    run()
