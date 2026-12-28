"""Research K8. Confirm a small weak proposal before giving it a new track."""
import math

from .geometry import iou
from .v3 import V3TrackManager


class WeakStartManager(V3TrackManager):
    def __init__(self, fps, *, sample_hz=None):
        super().__init__(fps, 'K5')
        if sample_hz is not None and (not math.isfinite(sample_hz) or sample_hz <= 0):
            raise ValueError('invalid sample_hz')
        effective_hz = min(float(fps), 10.0) if sample_hz is None else float(sample_hz)
        self.sample_hz = effective_hz
        self._step_dt = 1.0 / effective_hz
        self.pending = []
        self.supported = []

    def update(self, detections, frame_index, *, low_confidence=(), frame=None,
               timestamp=None, exclude_boxes=()):
        stamp = frame_index/self.fps if timestamp is None else float(timestamp)
        min_dt = 0.5 * self._step_dt - 1e-6
        max_dt = 1.5 * self._step_dt + 1e-6
        prior = self.pending if self.last_time is not None and min_dt <= stamp-self.last_time <= max_dt else []
        weak = list(low_confidence)
        active = [t for t in self.active_tracks() if stamp-t.observed_at <= .400001]
        edges = [[j for j,d in enumerate(weak) if d.class_id == old.class_id and iou(old.bbox,d.bbox) >= .30]
                 for old,_ in prior]
        pending = []
        supported = []
        for j,d in enumerate(weak):
            if d.bbox[3]-d.bbox[1] > .08 or d.confidence < .06:
                continue
            if (any(iou(d.bbox,b.bbox) > .10 for b in detections) or
                any(iou(d.bbox,b.bbox) > .10 for i,b in enumerate(weak) if i != j)):
                continue
            parents = [i for i,neighbors in enumerate(edges) if j in neighbors]
            count = 1
            if len(parents)==1:
                i=parents[0]
                old,n=prior[i]
                if len(edges[i])==1 and iou(old.bbox,d.bbox)>=.5:
                    count=min(3,n+1)
            pending.append((d,count))
            if count<3:
                continue
            nearby = [t for t in active if iou(t.bbox,d.bbox)>.10]
            # A second observation can complete the bootstrapping of a weak-only track.
            # Never compete with an established or recently strong track.
            if nearby and not (len(nearby)==1 and nearby[0].hits==1 and
                               nearby[0].last_confidence<.18 and iou(nearby[0].bbox,d.bbox)>=.5):
                continue
            supported.append(j)
        # Keep actual confidences. No old frame or vote is inserted into a new history.
        promoted = [weak[j] for j in supported]
        remaining = [d for j,d in enumerate(weak) if j not in supported]
        tracks = super().update([*detections,*promoted],frame_index,low_confidence=remaining,
                                frame=frame,timestamp=timestamp,exclude_boxes=exclude_boxes)
        self.pending,self.supported = pending,promoted
        return tracks
