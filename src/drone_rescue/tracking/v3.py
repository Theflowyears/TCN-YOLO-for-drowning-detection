"""V3 causal tracking. A segment owns all temporal state. Identity is a display-only hint."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import Box, centroid, iou
from .tracker import Track, TrackManager, TrackObservation


STAGES = ('K0', 'Ktime', 'K1', 'K2', 'K3', 'K4', 'K5')
INF = 1e5
EPS = 1e-6


def _measurement(box):
    x,y,r,b = box
    if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
        raise ValueError('expected normalized xyxy detection')
    return np.array([*centroid(box),r-x,b-y], dtype=float)


def _box(vector):
    x,y,w,h = vector[:4]
    w,h = np.clip([w,h],1e-6,1.)
    return tuple(map(float,np.clip([x-w/2,y-h/2,x+w/2,y+h/2],0,1)))


def _hist(image,box):
    if image is None:
        return None
    h,w = image.shape[:2]
    l,t,r,b = np.rint(np.array(box)*[w,h,w,h]).astype(int)
    if min(r-l,b-t) < 8:
        return None
    dx,dy = (r-l)//6,(b-t)//6
    patch = image[t+dy:b-dy,l+dx:r-dx]
    hist = cv2.calcHist([cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)],[0,1,2],None,
                        [12,4,4],[0,180,0,256,0,256]).ravel()
    return hist / hist.sum()


def _distance(a,b):
    if a is None or b is None:
        return None
    return float(np.clip(1-np.minimum(a,b).sum(),0,1))


def _background(image,boxes):
    h,w = image.shape[:2]
    if max(w,h)>640:
        ratio = 640/max(w,h)
        image = cv2.resize(image,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.full_like(gray,255)
    h,w = gray.shape
    for x,y,r,b in boxes:
        cv2.rectangle(mask,(int(x*w)-3,int(y*h)-3),(int(r*w)+3,int(b*h)+3),0,-1)
    return gray,mask


def _camera(before,current):
    """Estimate normalized previous-to-current similarity transform at reduced resolution."""
    info = dict(applied=False,points=0,inlier_ratio=0.,reason='unavailable')
    if before is None or current is None or before[0].shape!=current[0].shape:
        return None,info
    old,mask = before
    new,safe = current
    h,w = old.shape
    src = cv2.goodFeaturesToTrack(old,300,.015,7,mask=mask)
    info['reason']='too_few_features'
    if src is None or len(src)<30:
        return None,info
    dst,ok,err = cv2.calcOpticalFlowPyrLK(old,new,src,None,winSize=(19,19),maxLevel=3)
    if dst is None:
        return None,info
    x,y = dst.reshape(-1,2).T
    keep = (ok.ravel()>0)&(err.ravel()<30)&(x>=0)&(x<w)&(y>=0)&(y<h)
    ids = np.flatnonzero(keep)
    ids = ids[safe[y[ids].astype(int),x[ids].astype(int)]>0]
    info['points']=len(ids)
    if len(ids)<30:
        return None,info
    a,b = src[ids,0],dst[ids,0]
    m,inside = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.)
    info['reason']='unstable_transform'
    if m is None or not np.isfinite(m).all():
        return None,info
    info['inlier_ratio']=float(inside.mean())
    if inside.sum()<30 or inside.mean()<.60:
        return None,info
    residual = np.linalg.norm(a@m[:,:2].T+m[:,2]-b,axis=1)
    info['residual_px']=float(np.median(residual[inside.ravel()>0]))
    if (info['residual_px']>1.5 or not .85<=np.linalg.det(m[:,:2])<=1.15 or
            np.linalg.norm(m[:,2]/[w,h])>.25):
        return None,info
    matrix = np.diag([1/w,1/h])@m@np.diag([w,h,1])
    info.update(applied=True,reason='consistent_background',matrix=matrix.tolist())
    return matrix,info


@dataclass
class V3Track(Track):
    identity: str = ''
    ambiguous: bool = False
    predicted_box: Box | None = None
    filtered_box: Box | None = None
    residual: float = 0.
    uncertainty: float = 0.
    observed_at: float = 0.
    state: np.ndarray = field(default_factory=lambda:np.zeros(8),repr=False)
    covariance: np.ndarray = field(default_factory=lambda:np.eye(8),repr=False)
    hist: np.ndarray | None = field(default=None,repr=False)

    def predict(self,dt,matrix):
        transition = np.eye(8)
        transition[:4,4:] = np.eye(4)*dt
        offset = np.zeros(8)
        if matrix is not None:
            change = np.eye(8)
            change[:2,:2] = change[4:6,4:6] = matrix[:,:2]
            scale = math.sqrt(np.linalg.det(matrix[:,:2]))
            for j in [2,3,6,7]:
                change[j,j]=scale
            transition = change@transition
            offset[:2]=matrix[:,2]
        self.state = transition@self.state+offset
        self.state[2:4] = np.clip(self.state[2:4],1e-6,1.)
        self.predicted_box = _box(self.state)
        size = _measurement(self.bbox)[2:]
        noise = np.diag(np.tile(size,4)*[.06,.06,.05,.05,.5,.5,.1,.1])**2
        self.covariance = transition@self.covariance@transition.T+noise*min(dt/.1,4)
        self.uncertainty = math.sqrt(float(np.trace(self.covariance[:2,:2])))

    def observe(self,detection,stamp,index,appearance,ambiguous):
        value = _measurement(detection.bbox)
        if self.hits:
            self.residual = float(np.linalg.norm(value[:2]-self.state[:2]))
            noise = np.diag(np.tile(value[2:],2)*[.12,.12,.18,.18])**2
            gain = np.linalg.solve(self.covariance[:4,:4]+noise,self.covariance[:4]).T
            self.state += gain@(value-self.state[:4])
            ik = np.eye(8)
            ik[:, :4] -= gain
            self.covariance = ik @ self.covariance @ ik.T + gain @ noise @ gain.T
            self.covariance = 0.5 * (self.covariance + self.covariance.T)
            self.velocity = (float(self.state[4]), float(self.state[5]))
        else:
            self.state[:4] = value
            self.covariance = np.diag(np.tile(value[2:],4)*[.12,.12,.18,.18,2,2,.4,.4])**2
            self.predicted_box = detection.bbox
        self.filtered_box = _box(self.state)
        self.bbox = detection.bbox
        self.ambiguous = ambiguous
        self.observed_at = stamp
        self.age = 0
        self.hits += 1
        self.last_confidence = detection.confidence
        self.samples.append(TrackObservation(index,self.bbox,detection.class_id,detection.confidence))
        if not ambiguous and appearance is not None:
            self.hist = appearance if self.hist is None else .8*self.hist+.2*appearance


def _cost(track,det,appearance,use_appearance,ratio_limit,weak=False):
    pred = track.predicted_box
    x,y,r,b = det.bbox
    w,h = r-x,b-y
    scale = math.hypot(w,h)
    area = (pred[2]-pred[0])*(pred[3]-pred[1])
    ratio = max(area,w*h)/max(min(area,w*h),1e-12)
    if ratio_limit and ratio>ratio_limit:
        return INF
    overlap = iou(pred,det.bbox)
    d = math.dist(centroid(pred),centroid(det.bbox))/scale
    if (weak and overlap<.25) or (overlap<.05 and d>.5):
        return INF
    terms = [(.35,1-overlap),(.25,min(d,1)),(.15,1-1/ratio)]
    if use_appearance:
        difference = _distance(track.hist,appearance)
        if difference is not None:
            terms.append((.15,difference))
        v = track.state[4:6]
        displacement = np.subtract(centroid(det.bbox),centroid(track.bbox))
        den = np.linalg.norm(v)*np.linalg.norm(displacement)
        if den>1e-8:
            terms.append((.10,float(np.clip((1-v.dot(displacement)/den)/2,0,1))))
    return sum(x*y for x,y in terms)/sum(x for x,_ in terms)


def _ambiguous(c,i,j):
    return any(len(v)>1 and np.min(np.delete(v,k))-c[i,j]<.10-1e-9
               for v,k in ((c[i],j),(c[:,j],i)))


def _assign(tracks,candidates,*,appearance,ratio_limit,weak=False,recover=False,strict=False):
    if not tracks or not candidates:
        return [],set(),set()
    costs = np.array([[_cost(t,d,h,appearance,ratio_limit,weak) for d,h in candidates] for t in tracks])
    if recover:
        for i,t in enumerate(tracks):
            for j,(d,h) in enumerate(candidates):
                diff = _distance(t.hist,h)
                if diff is None or diff>.2 or iou(t.predicted_box,d.bbox)<.4:
                    costs[i,j]=INF
    cap = .35 if recover else .50 if weak else .55
    ii,jj = linear_sum_assignment(np.where(costs<=cap,costs,INF))
    pairs,uncertain,conflict = [],set(),set()
    for i,j in zip(ii,jj):
        if costs[i,j]>cap:
            continue
        if strict and _ambiguous(costs,i,j):
            uncertain.update(np.flatnonzero(costs[i]<=cap))
            conflict.update(np.flatnonzero(costs[:,j]<=cap))
        else:
            pairs.append((i,j))
    return [(i,j) for i,j in pairs if i not in conflict and j not in uncertain],uncertain,conflict


class V3TrackManager(TrackManager):
    """K0 reproduces the 14-frame limit. Later stages age by elapsed time."""

    def __init__(self, fps, stage='K5', min_hits=1, max_area_ratio=3., id_prefix=''):
        if not math.isfinite(fps) or fps<=0 or stage not in STAGES:
            raise ValueError('invalid clock or tracking stage')
        super().__init__(max_age=min(14,math.floor(.4*fps)),min_hits=min_hits,
                         max_area_ratio=max_area_ratio,id_prefix=id_prefix)
        self.fps=fps
        self.stage=stage
        self.rank=STAGES.index(stage)-1
        self.last_time=None
        self.last_frame=-1
        self.background=None
        self.camera=dict(applied=False,reason='disabled')
        self.last_camera_shift = (0.0, 0.0)
        self.camera_shifts: dict[int, tuple[float, float]] = {}
        self.retired=[]
        self.duplicates=0
        self.unassigned_boxes=[]

    def _finish(self,t):
        del self._tracks[t.track_id]
        self._finished.append(t)

    def _age_and_evict(self,frame_index):
        if self.stage=='K0':
            return super()._age_and_evict(frame_index)
        for t in self.active_tracks():
            t.age=frame_index-t.last_index
            if self.last_time-t.observed_at>.4+EPS:
                self._finish(t)
                if self.rank>=4 and t.hist is not None and not t.ambiguous and t.hits>=2:
                    self.retired.append(t)

    def update(self,detections,frame_index,*,low_confidence=(),frame=None,timestamp=None,exclude_boxes=()):
        stamp=frame_index/self.fps if timestamp is None else float(timestamp)
        if (not math.isfinite(stamp) or stamp<0 or frame_index<=self.last_frame or
                self.last_time is not None and stamp<=self.last_time):
            raise ValueError('non-monotone tracking clock')
        for d in (*detections,*low_confidence):
            _measurement(d.bbox)
            if not 0<=d.confidence<=1:
                raise ValueError('bad confidence')
        dt=0. if self.last_time is None else stamp-self.last_time
        self.last_time,self.last_frame=stamp,frame_index
        if self.rank<=0:
            result=super().update(detections,frame_index,low_confidence=low_confidence)
            for t in self.active_tracks():
                if t.last_index==frame_index:
                    t.identity,t.ambiguous=t.track_id,False
                    t.predicted_box=t.filtered_box=t.bbox
                    t.residual=t.uncertainty=0.
                    t.observed_at=stamp
            return result

        self._age_and_evict(frame_index)
        self.retired=[t for t in self.retired if stamp-t.observed_at<=1.2+EPS]
        tracks=self.active_tracks()
        matrix=None
        if self.rank>=2:
            boxes=[d.bbox for d in (*detections,*low_confidence)]+list(exclude_boxes)
            bg=_background(frame,boxes) if frame is not None else None
            matrix,self.camera=_camera(self.background if dt<=.4+EPS else None,bg)
            shift = (float(matrix[0, 2]), float(matrix[1, 2])) if matrix is not None else (0.0, 0.0)
            self.last_camera_shift = shift
            self.camera_shifts[int(frame_index)] = shift
            self.background=bg
        for t in tracks+self.retired:
            t.predict(dt,matrix)
        appearance=self.rank>=3
        strict=self.rank>=4
        opts=dict(appearance=appearance,ratio_limit=self.max_area_ratio,strict=strict)
        assigned=set()
        frozen=set()
        taken=[]
        self.duplicates=0
        self.unassigned_boxes=[]

        def candidates(items):
            kept=[]
            for d in sorted(items,key=lambda d:-d.confidence) if self.rank>=5 else items:
                if self.rank>=5 and any(iou(d.bbox,b)>.95 for b in taken):
                    self.duplicates+=1
                    continue
                kept.append((d,_hist(frame,d.bbox) if appearance else None))
                taken.append(d.bbox)
            return kept

        strong=candidates(detections)
        weak=candidates(low_confidence)
        def match(pool,items,is_weak):
            pairs,uncertain,conflict=_assign(pool,items,weak=is_weak,**opts)
            for i in conflict:
                pool[i].ambiguous=True
                frozen.add(pool[i].track_id)
            self.unassigned_boxes.extend(items[j][0].bbox for j in sorted(uncertain))
            for i,j in pairs:
                d,h=items[j]
                pool[i].observe(d,stamp,frame_index,h,False)
                assigned.add(pool[i].track_id)
            return {j for _,j in pairs},uncertain
        used,uncertain=match(tracks,strong,False)
        pool=[t for t in self.active_tracks() if t.track_id not in assigned|frozen and t.hits>=max(2,self.min_hits)]
        match(pool,weak,True)

        # Do not write ambiguous measurements into any motion or alarm history,
        # nor spawn duplicate competing IDs for the next assignment.
        available=[j for j in range(len(strong)) if j not in used|uncertain]
        recovered={}
        if self.retired and available:
            pairs,_,_=_assign(self.retired,[strong[j] for j in available],recover=True,**opts)
            recovered={available[j]:self.retired[i].identity for i,j in pairs}
            self.retired=[t for t in self.retired if t.identity not in recovered.values()]
        for j in available:
            d,h=strong[j]
            key=f'{self.id_prefix}{self._next_id}'
            self._next_id+=1
            t=V3Track(track_id=key,bbox=d.bbox,identity=recovered.get(j,key))
            t.observe(d,stamp,frame_index,h,False)
            self._tracks[key]=t
        return [t for t in self.active_tracks() if t.hits>=self.min_hits]


def estimate_camera_shifts_for_video(
    video_path,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
    sample_hz: float = 10.0,
    boxes_by_frame: dict[int, list] | None = None,
) -> dict[int, tuple[float, float]]:
    """Estimate per-frame normalized camera shifts [dx, dy] over a video clip sequentially."""
    if not math.isfinite(sample_hz) or sample_hz <= 0:
        raise ValueError("sample_hz must be positive and finite")
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps < float("inf"):
            raise ValueError(f"video unreadable or lacks fps: {video_path}")
        total_fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if start_frame < 0 or (end_frame is not None and end_frame <= start_frame):
            raise ValueError("invalid video interval")
        if start_frame and not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
            raise ValueError(f"cannot seek to frame {start_frame}")
        frame_limit = (total_fc - start_frame) if end_frame is None else (end_frame - start_frame)
        sampling_interval = max(1.0, fps / sample_hz)
        shifts: dict[int, tuple[float, float]] = {}
        prev_bg = None
        prev_stamp = None
        sample_index = 0
        boxes = boxes_by_frame or {}
        for clip_idx in range(frame_limit):
            ok, frame = cap.read()
            if not ok:
                break
            is_sample = clip_idx == round(sample_index * sampling_interval)
            if is_sample:
                sample_index += 1
            if not is_sample and clip_idx not in boxes:
                continue
            stamp = clip_idx / fps
            dt = 0.0 if prev_stamp is None else stamp - prev_stamp
            bg = _background(frame, boxes.get(clip_idx, ()))
            matrix, info = _camera(prev_bg if dt <= 0.4 + EPS else None, bg)
            shift = (float(matrix[0, 2]), float(matrix[1, 2])) if matrix is not None else (0.0, 0.0)
            shifts[clip_idx] = shift
            prev_bg = bg
            prev_stamp = stamp
        return shifts
    finally:
        cap.release()

