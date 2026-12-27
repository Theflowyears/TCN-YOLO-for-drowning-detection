"""Causal reliability gate for a tracked person. All time arguments are in seconds."""
from collections import deque
from dataclasses import dataclass
from math import dist, isfinite
from statistics import median

from drone_rescue.tracking.association import assign, MotionState
from drone_rescue.tracking.geometry import Detection, iou, centroid


class ApproachGate:
    """Discount a sustained approach to another, less mobile water target."""

    def __init__(self):
        self.frames = deque(maxlen=12)
        self.approaches = {}

    def update(self, time, boxes):
        if self.frames and time <= self.frames[-1][0]:
            raise ValueError("approach gate requires ordered frames")
        while self.frames and time - self.frames[0][0] > .85:
            self.frames.popleft()
        self.frames.append((time, dict(boxes)))
        self.approaches = {pair: value for pair, value in self.approaches.items()
                           if time - value[0] < 1.2 and all(k in boxes for k in pair)}
        factors = dict.fromkeys(boxes, 1.)
        for key, box in boxes.items():
            scale = ((box[2] - box[0]) * (box[3] - box[1])) ** .5
            if scale <= 0:
                continue
            for other, candidate in boxes.items():
                if other == key or iou(box, candidate) > .1:
                    continue
                if dist(centroid(box), centroid(candidate)) > 5 * scale:
                    continue
                common = [(centroid(frame[key]), centroid(frame[other]))
                          for _, frame in self.frames if key in frame and other in frame]
                if len(common) < 5:
                    continue
                # Use short medians so detector jitter does not masquerade as a change of course.
                smooth = [(tuple(median(p[0][axis] for p in common[i:i+3]) for axis in (0, 1)),
                           tuple(median(p[1][axis] for p in common[i:i+3]) for axis in (0, 1)))
                          for i in range(len(common)-2)]
                (start, ref), (end, target) = smooth[0], smooth[-1]
                motion = dist(start, end)
                closing = dist(start, ref) - dist(end, target)
                # Camera pans and two parallel swimmers should not trigger this penalty.
                if motion < .35 * scale or dist(ref, target) > .5 * motion or closing < .6 * motion:
                    continue
                path = sum(dist(a[0], b[0]) for a, b in zip(smooth, smooth[1:]))
                if motion >= .6 * path:
                    self.approaches[key, other] = (time, .4 * min(1., closing / scale))
        for (key, _), (stamp, penalty) in self.approaches.items():
            factors[key] = min(factors[key], 1. - penalty * min(1., (1.2 - time + stamp) / .4))
        return factors


def route_heads(box, surface, aerial):
    """Blend specialists continuously between 3% and 8% of frame linear scale."""
    x, y, right, bottom = box
    size = ((right - x) * (bottom - y)) ** .5
    weight = min(1., max(0., (.08 - size) / .05))
    return tuple(a * weight + s * (1 - weight) for s, a in zip(surface, aerial, strict=True))


def match_people(tracks, people):
    """A person cannot validate multiple neighboring water detections."""
    ids = list(tracks)
    detections = [Detection(0, tuple(box), conf) for box, conf in people if conf >= .12]
    pairs = assign([MotionState(tracks[key]) for key in ids], detections, 0,
                   gate=.25, min_iou=.25, w_iou=1., w_vel=0., w_area=0.)
    return {ids[i] for i, _ in pairs}


def match_track_poses(tracks, poses):
    """Assign each skeleton once and return {track_id: joints}."""
    keys = list(tracks)
    pairs = assign([MotionState(tracks[key]) for key in keys],
                   [Detection(0, tuple(box)) for box, _ in poses], 0,
                   gate=.3, min_iou=.3, w_iou=1., w_vel=0., w_area=0.)
    return {keys[i]: poses[j][1] for i, j in pairs}


def match_signals(tracks, poses, *, require_head=False):
    """Assign each skeleton once. A lifted wrist is only contextual evidence."""
    matched = match_track_poses(tracks, poses)
    signals = set()
    for key, joints in matched.items():
        if require_head and (joints[0][2] < .7 or max(joints[1][2], joints[2][2]) < .6):
            continue
        for wrist in (9, 10):
            hand, shoulder = joints[wrist], joints[wrist - 4]
            if min(hand[2], shoulder[2]) >= .4 and hand[1] < shoulder[1]:
                signals.add(key)
    return signals


class SignalGate:
    """Repeated arm signals may support a moderate TCN score, never start a risk by themselves."""

    def __init__(self):
        self.samples = deque(maxlen=9)

    def update(self, time, signal, risk):
        while self.samples and time - self.samples[0][0] > .8 + 1e-6:
            self.samples.popleft()
        self.samples.append((time, signal))
        votes = [t for t, present in self.samples if present]
        if len(votes) < 3 or time - votes[-1] > .21:
            return risk
        return min(1., risk * (1 + .65 * len(votes) / len(self.samples)))


@dataclass(frozen=True)
class Decision:
    risk: float
    reliability: float
    action: float
    reason: str


class TrackGate:
    """YOLO establishes support, while the TCN supplies the only positive risk evidence."""

    def __init__(self, confidence: float):
        if not 0 < confidence <= 1:
            raise ValueError("positive YOLO confirmation threshold required")
        self.confidence = confidence
        self.history = deque(maxlen=32)

    def _prepare_history(self, time, confidence, window, latest):
        if not isfinite(time) or not all(0 <= x <= 1 for x in (confidence, window, latest)):
            raise ValueError("expected finite time and probabilities")
        if self.history and time <= self.history[-1][0]:
            raise ValueError("track observations must advance in time")
        if self.history and time - self.history[-1][0] > .4 + 1e-6:
            self.history.clear()
        while self.history and time - self.history[0][0] > .8 + 1e-6:
            self.history.popleft()

    def _validate_support(self, time, box, confidence, action, verified):
        self.history.append((time, box, confidence, action, verified))
        strong = [t for t, _, c, _, _ in self.history if c >= self.confidence]
        if len(strong) < 3 or strong[-1] - strong[0] < .19:
            return 0., "unconfirmed"
        if time - strong[-1] > .21:
            return 0., "weak_only"
        rows = list(self.history)
        if verified is not None:
            confirmations = [row[0] for row in rows if row[4]]
            if len(confirmations) < 2 or time - confirmations[-1] > .21:
                return 0., "unverified_person"
        support = len(strong) / len(rows)
        overlap = median(iou(a[1], b[1]) for a, b in zip(rows, rows[1:]))
        stability = min(1., overlap / .55)
        # Lower bounds prevent a brief occlusion or fast swimmer from being erased.
        return (.5 + .5 * support) * (.7 + .3 * stability), "supported"

    def update(self, time, box, confidence, window, latest, *, verified=None):
        self._prepare_history(time, confidence, window, latest)
        # Recent disagreement should temper, not amplify, a high window score.
        action = .6 * window + .4 * latest - .15 * abs(window - latest)
        reliability, reason = self._validate_support(time, box, confidence, action, verified)
        if reason != "supported":
            return Decision(0., 0., action, reason)
        recent = median(row[3] for row in list(self.history)[-5:])
        risk = reliability * min(action, .35 * action + .65 * recent)
        return Decision(risk, reliability, action, "supported")


class TemporalPriorityGate(TrackGate):
    """Evidence from the person's own motion drives risk. Localization only discounts it."""

    def __init__(self, confidence, temporal_weight=.85):
        super().__init__(confidence)
        if not .5 <= temporal_weight <= 1:
            raise ValueError("expected temporal weight between 0.5 and 1")
        self.temporal_weight = temporal_weight

    def update(self, time, box, confidence, window, latest, *, verified=None):
        if verified is None:
            raise ValueError("person review is required for temporal priority")
        self._prepare_history(time, confidence, window, latest)
        # Raw window and last-step heads must both contribute. Keep the prior score for
        # a brief dip only. Never copy observations to an unobserved frame.
        current = .65 * window + .35 * latest - .1 * abs(window - latest)
        reliability, reason = self._validate_support(time, box, confidence, current, verified)
        recent = [r[3] for r in self.history if time - r[0] <= .4 + 1e-6]
        action = .6 * current + .4 * median(recent)
        if reason != "supported" or not verified:
            return Decision(0., reliability, action, "unverified_person" if reason == "supported" else reason)
        # Multiplicative detector support cannot give high risk to a normal swimmer.
        factor = self.temporal_weight + (1 - self.temporal_weight) * reliability
        return Decision(action * factor, reliability, action, "supported")


def make_track_gate(confidence, temporal_weight=None):
    if temporal_weight is None:
        return TrackGate(confidence)
    return TemporalPriorityGate(confidence, temporal_weight)


def pose_adjusted_risk(signal, time, raised, decision, temporal_weight=None):
    augmented = signal.update(time, raised, decision.risk)
    if temporal_weight is None:
        return augmented
    # A raised hand is contextual. It must not turn an isolated pose into confirmation.
    return min(augmented, decision.risk * 1.05)
