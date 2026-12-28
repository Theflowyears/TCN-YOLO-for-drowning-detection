"""Run a detector and masked TCN on the same observed tracks."""
from __future__ import annotations

import math
from collections import deque
from itertools import batched
from pathlib import Path

import cv2
import torch
from torchvision.ops import nms

from drone_rescue.pipeline import detector_log_odds, fuse_scores, resolve_detection_mode
from drone_rescue.inference.cooperation import (
    ApproachGate, SignalGate, make_track_gate, pose_adjusted_risk, match_people, match_signals, match_track_poses, route_heads,
)
from drone_rescue.temporal.appearance import FeatureBackbone, _normalize_batch, crop_target
from drone_rescue.temporal.kinematics import KINEMATICS_DIM, kinematics
from drone_rescue.temporal.motion import (
    MOTION_APPEARANCE_DIM, MOTION_PROFILE, MULTIMODAL_DIM, MULTIMODAL_PROFILE,
    motion_descriptor, motion_patch, pose_descriptor, project_appearance,
)
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.temporal.video_clip import (
    VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW, VESSEL_COCO_CLASSES,
    Swin3DMultiScaleEncoder, crop_square_rgb, filter_vessel_verified,
)
from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.tracker import TrackManager


def clocked_clip(buffer, tick, crops):
    """Retain 16 clock slots. Repeat the last available crop only as masked RGB padding."""
    if buffer and tick <= buffer[-1][0]:
        raise ValueError("non-increasing video clock")
    first = tick - VIDEO_CLIP_WINDOW + 1
    while buffer and buffer[0][0] < first:
        buffer.popleft()
    buffer.append((tick, crops))
    observed = dict(buffer)
    last = buffer[0][1]
    sequence, valid = [], []
    for i in range(first, tick + 1):
        last = observed.get(i, last)
        sequence.append(last)
        valid.append(i in observed)
    return sequence, valid


def predict_detections(detector, frames, *, confidence: float, imgsz: int,
                       device: str) -> list[list[Detection]]:
    results = detector.predict(frames, conf=confidence, imgsz=imgsz,
                               device=device, verbose=False)
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            raise ValueError("YOLO weights must provide object-detection boxes")
        rows = torch.column_stack((boxes.cls, boxes.xyxyn, boxes.conf)).cpu().tolist()
        detections.append([Detection(int(cls), (x1, y1, x2, y2), conf)
                           for cls, x1, y1, x2, y2, conf in rows])
    return detections


def seam_duplicate(part, edges, whole):
    """Reject only a weaker tile fragment with a stronger box crossing its cut."""
    l,t,r,b=part.bbox
    for other in whole:
        if other.class_id!=part.class_id or other.confidence<=part.confidence:
            continue
        x,y,u,v=other.bbox
        if not any(flag and crossed for flag,crossed in zip(edges,(x<l<u,y<t<v,x<r<u,y<b<v))):
            continue
        overlap=max(0,min(r,u)-max(l,x))*max(0,min(b,v)-max(t,y))
        area=min((r-l)*(b-t),(u-x)*(v-y))
        if area>0 and overlap>=.5*area:
            return True
    return False


def predict_tiled(detect, frames, *, grid: int = 2, guard_seams=False) -> list[list[Detection]]:
    """Add overlapping grid views and merge their boxes in full-frame coordinates."""
    if grid not in (2, 3):
        raise ValueError("tile grid must be 2 or 3")
    tile_fraction = 1.2 / grid
    results = []
    for frame in frames:
        height, width = frame.shape[:2]
        tile_width, tile_height = round(width * tile_fraction), round(height * tile_fraction)
        regions = [(0, 0, width, height)]
        if 0 < tile_width < width and 0 < tile_height < height:
            xs = sorted({round(i * (width - tile_width) / (grid - 1)) for i in range(grid)})
            ys = sorted({round(i * (height - tile_height) / (grid - 1)) for i in range(grid)})
            regions.extend((x, y, tile_width, tile_height) for y in ys for x in xs)
        views = [frame[y:y + h, x:x + w] for x, y, w, h in regions]
        candidates = []
        cuts = []
        for detections, (x, y, w, h) in zip(detect(views), regions, strict=True):
            for detection in detections:
                x1, y1, x2, y2 = detection.bbox
                box = ((x + x1 * w) / width, (y + y1 * h) / height,
                       (x + x2 * w) / width, (y + y2 * h) / height)
                candidates.append(Detection(detection.class_id, box, detection.confidence))
                if guard_seams:
                    cuts.append((x>0 and x1*w<=1,y>0 and y1*h<=1,
                                 x+w<width and (1-x2)*w<=1,y+h<height and (1-y2)*h<=1))
        if guard_seams:
            whole=[d for d,c in zip(candidates,cuts) if not any(c)]
            candidates=[d for d,c in zip(candidates,cuts) if not any(c) or not seam_duplicate(d,c,whole)]
        if candidates:
            keep = nms(torch.tensor([item.bbox for item in candidates]),
                       torch.tensor([item.confidence for item in candidates]), 0.5)
            candidates = [candidates[index] for index in keep.tolist()]
        results.append(candidates)
    return results


def merge_person_proposals(primary, secondary):
    """One proposal per matched person. Never sum correlated detector confidences."""
    candidates = list(primary) + list(secondary)
    if any(item.class_id != 0 for item in candidates):
        raise ValueError("single-class person detectors required")
    if not candidates:
        return []
    keep = nms(torch.tensor([item.bbox for item in candidates],dtype=torch.float32),
               torch.tensor([item.confidence for item in candidates],dtype=torch.float32),.5)
    return [candidates[i] for i in keep.tolist()]


class JointScorer:
    """Produce calibrated risk probabilities from fresh YOLO and TCN evidence."""

    use_motion = False
    use_multimodal = False
    use_video_clip = False
    video_encoder = None
    tracking_confidence = None
    secondary_detector = None
    temporal_weight = None
    cooperative = False
    approach_gate = False
    reviewer = pose = vessel_detector = None
    vessel_overlap = 0.45
    review_scale = None
    diagnostics = None
    normality = None

    def __init__(self, detector_weights: Path, temporal_weights: Path, *, device: str = "cpu",
                 confidence: float = 0.10, fusion_weight: float = 0.6,
                 detector_temperature: float = 1.0, frame_score_weight: float = 0.0,
                 imgsz: int = 640, tiled: bool = False, tile_grid: int = 2,
                 tracking_confidence: float | None = None, cooperative: bool = False,
                 aerial_weights: Path | None = None, approach_gate: bool = False,
                 review_weights: Path | None = None, pose_weights: Path | None = None,
                 vessel_weights: Path | None = None, vessel_overlap: float = 0.45,
                 require_head: bool = False, review_scale: float | None = None,
                 temporal_weight: float | None = None, secondary_weights: Path | None = None,
                 normality_weights: Path | str | None = None):
        if review_scale is not None and (review_scale not in (2, 3) or review_weights is None):
            raise ValueError("local review needs a reviewer and scale 2 or 3")
        if temporal_weight is not None:
            if not (cooperative and review_weights and aerial_weights):
                raise ValueError("temporal priority requires both TCN heads and person review")
            make_track_gate(confidence, temporal_weight)
        self.temporal_weight = temporal_weight
        self.review_scale = review_scale
        from ultralytics import YOLO

        if not 0 <= confidence <= 1 or not 0 <= fusion_weight <= 1:
            raise ValueError("confidence and fusion_weight must be between 0 and 1")
        if tracking_confidence is not None and not 0 < tracking_confidence < confidence:
            raise ValueError("tracking confidence must be positive and below detection confidence")
        if not 0 <= frame_score_weight <= 1:
            raise ValueError("frame_score_weight must be between 0 and 1")
        if not math.isfinite(detector_temperature) or detector_temperature <= 0:
            raise ValueError("detector_temperature must be positive and finite")
        if tile_grid not in (2, 3) or (tile_grid != 2 and not tiled):
            raise ValueError("a 3-by-3 tile grid requires tiled detection")
        self.device = torch.device(device)
        self.detector = YOLO(str(detector_weights))
        if secondary_weights:
            if not cooperative or not tiled or not review_weights or not aerial_weights:
                raise ValueError("a second detector requires tiled, reviewed joint inference")
            self.secondary_detector = YOLO(str(secondary_weights))
            if len(self.secondary_detector.names)!=1 or len(self.detector.names)!=1:
                raise ValueError("expected two single-class person detectors")
        self.class_aware = resolve_detection_mode(len(self.detector.names)) == "legacy_3class"
        self.temporal, checkpoint = load_tcn_checkpoint(temporal_weights, device=self.device)
        if normality_weights is not None:
            from drone_rescue.temporal.normality import load_normality_checkpoint

            self.normality, _ = load_normality_checkpoint(normality_weights, device=self.device)
        else:
            self.normality = None
        self.training_groups = set(checkpoint.get("training_groups", ()))
        self.window = int(checkpoint["window"])
        self.min_length = int(checkpoint.get("min_length", 4))
        self.temperature = float(checkpoint.get("temperature", 1.0))
        if not 1 <= self.min_length <= self.window:
            raise ValueError("TCN min_length must fit its window")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("TCN temperature must be positive and finite")
        self.feature_dim = int(checkpoint["feature_dim"])
        feature_profile = checkpoint.get("feature_profile")
        self.use_motion = feature_profile in (MOTION_PROFILE, MULTIMODAL_PROFILE)
        self.use_multimodal = feature_profile == MULTIMODAL_PROFILE
        self.use_video_clip = feature_profile == VIDEO_CLIP_PROFILE
        if self.normality is not None and not self.use_motion:
            raise ValueError("normality_weights requires a motion TCN profile")
        if cooperative and (self.class_aware or not (self.use_motion or self.use_video_clip) or confidence <= 0 or frame_score_weight):
            raise ValueError("cooperative mode requires single-class YOLO, motion or video TCN, positive confidence and automatic head weighting")
        if feature_profile not in (None, MOTION_PROFILE, MULTIMODAL_PROFILE, VIDEO_CLIP_PROFILE):
            raise ValueError(f"unsupported TCN feature profile: {feature_profile}")
        if feature_profile == MOTION_PROFILE and self.feature_dim != KINEMATICS_DIM + MOTION_APPEARANCE_DIM:
            raise ValueError("TCN motion feature width does not match its profile")
        if feature_profile == MULTIMODAL_PROFILE and self.feature_dim != MULTIMODAL_DIM:
            raise ValueError("TCN multimodal feature width does not match its profile")
        if feature_profile == VIDEO_CLIP_PROFILE and self.feature_dim != VIDEO_CLIP_DIM:
            raise ValueError("video clip classifier width does not match its profile")
        self.aerial = None
        if aerial_weights:
            if not cooperative or checkpoint.get("branch") != "surface":
                raise ValueError("aerial specialist requires cooperative mode and a surface TCN")
            self.aerial, aerial = load_tcn_checkpoint(aerial_weights, device=self.device)
            if (aerial.get("branch") != "aerial" or not aerial.get("training_groups")
                    or not self.training_groups or any(aerial.get(k) != checkpoint.get(k)
                    for k in ("window", "min_length", "feature_dim", "feature_profile"))):
                raise ValueError("incompatible aerial specialist or missing training sources")
            self.aerial_temperature = float(aerial.get("temperature", 1.))
            if not math.isfinite(self.aerial_temperature) or self.aerial_temperature <= 0:
                raise ValueError("invalid aerial TCN temperature")
            self.training_groups.update(aerial["training_groups"])
        if self.use_video_clip:
            self.video_encoder = Swin3DMultiScaleEncoder().to(self.device).eval()
            self.backbone = None
        else:
            self.backbone = (FeatureBackbone().to(self.device).eval()
                             if self.use_multimodal or (not self.use_motion and self.feature_dim != KINEMATICS_DIM)
                             else None)
        if not self.use_multimodal and self.backbone and self.feature_dim != self.backbone.feature_dim + KINEMATICS_DIM:
            raise ValueError(f"unsupported TCN feature dimension: {self.feature_dim}")
        self.confidence = confidence
        self.tracking_confidence = tracking_confidence
        self.cooperative = cooperative
        if approach_gate and not cooperative:
            raise ValueError("approach gate requires cooperative mode")
        self.approach_gate = approach_gate
        if require_head and not pose_weights:
            raise ValueError("head evidence requires pose weights")
        self.require_head = require_head
        if (review_weights or pose_weights or vessel_weights) and not cooperative:
            raise ValueError("auxiliary detectors require cooperative mode")
        if vessel_weights and not review_weights:
            raise ValueError("vessel exclusion requires person review")
        if not 0 < vessel_overlap <= 1:
            raise ValueError("vessel_overlap must be in (0, 1]")
        self.vessel_overlap = float(vessel_overlap)
        if vessel_weights:
            self.vessel_detector = YOLO(str(vessel_weights))
        if review_weights:
            self.reviewer = YOLO(str(review_weights))
            if self.reviewer.names.get(0) != "person":
                raise ValueError("reviewer class zero must be person")
        if pose_weights:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            self.pose = ort.InferenceSession(str(pose_weights), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        self.fusion_weight = fusion_weight
        self.detector_temperature = detector_temperature
        self.frame_score_weight = frame_score_weight
        self.imgsz = imgsz
        self.tiled = tiled
        self.tile_grid = tile_grid

    def detect(self, frames) -> list[list[Detection]]:
        if self.tiled:
            return predict_tiled(self._detect_views, frames, grid=self.tile_grid,
                                 guard_seams=getattr(self,'guard_seams',False))
        return self._detect_views(frames)

    def _detect_views(self, frames) -> list[list[Detection]]:
        opts=dict(confidence=self.tracking_confidence or self.confidence, imgsz=self.imgsz,
                  device=str(self.device))
        primary=predict_detections(self.detector, frames, **opts)
        if self.secondary_detector is None:
            return primary
        secondary=predict_detections(self.secondary_detector, frames, **opts)
        return [merge_person_proposals(a,b) for a,b in zip(primary,secondary,strict=True)]

    @torch.inference_mode()
    def score_images(self, indexed_images, *, max_age: int, batch_size: int = 4,
                     motion_frame_scale: float = 1.0):
        """Yield observations and joint scores for one ordered source sequence."""
        if self.cooperative:
            # Match the 0.4 s gap cutoff in the 30 Hz motion training data.
            max_age = min(max_age, math.floor(12 / motion_frame_scale + 1e-8))
        manager = TrackManager(max_age=max_age, min_hits=1,
                               max_area_ratio=3.0 if self.cooperative else None)
        stage = getattr(self, 'tracking_stage', None)
        if stage:
            from drone_rescue.tracking.v3 import V3TrackManager
            fps = 30 / motion_frame_scale
            manager = V3TrackManager(fps=fps, stage=stage, min_hits=1, max_area_ratio=3.)
            self.camera_shifts = manager.camera_shifts
            self.sample_clock = {}
            self.trace_tracking = []
        else:
            self.camera_shifts = None
        histories = {}
        patches = {}
        prev_poses = {}
        gates = {}
        signals = {}
        approach = ApproachGate() if self.approach_gate else None
        for batch in batched(indexed_images, batch_size):
            indices, images = zip(*batch)
            detections = self.detect(list(images))
            for frame, index, boxes in zip(images, indices, detections, strict=True):
                extras = {}
                if stage:
                    self.sample_clock[index] = len(self.sample_clock)
                    corrected=[]
                    clipped=0
                    for det in boxes:
                        if not all(math.isfinite(x) for x in det.bbox):
                            raise ValueError('non-finite detector coordinates')
                        b=tuple(min(1.,max(0.,x)) for x in det.bbox)
                        if b[2]>b[0] and b[3]>b[1]:
                            corrected.append(Detection(det.class_id,b,det.confidence))
                            clipped+=int(b!=tuple(det.bbox))
                    dropped=len(boxes)-len(corrected)
                    boxes=corrected
                    extras = dict(frame=frame, timestamp=index/fps)
                if self.tracking_confidence is None:
                    tracks = manager.update(boxes, index, **extras)
                else:
                    strong = [box for box in boxes if box.confidence >= self.confidence]
                    weak = tuple(box for box in boxes if box.confidence < self.confidence)
                    tracks = manager.update(strong, index, low_confidence=weak, **extras)
                for expired in manager.finished_tracks():
                    histories.pop(expired.track_id, None)
                    patches.pop(expired.track_id, None)
                    prev_poses.pop(expired.track_id, None)
                    gates.pop(expired.track_id, None)
                    signals.pop(expired.track_id, None)
                manager.clear_finished()
                observed = {track.track_id: track.bbox for track in tracks if track.last_index == index}
                if stage:
                    self.trace_tracking.append(dict(frame=index,time=index/fps,camera=manager.camera,
                        dropped=dropped,clipped=clipped,duplicates=manager.duplicates,
                        uncertain=getattr(manager,'unassigned_boxes',[]),
                        detections=[(d.bbox,d.confidence,d.class_id) for d in boxes],
                        tracks=[dict(track=t.track_id,box=t.bbox,identity=t.identity,
                                    predicted=t.predicted_box,filtered=t.filtered_box,
                                    ambiguous=t.ambiguous,residual=t.residual,uncertainty=t.uncertainty)
                                for t in tracks if t.last_index==index]))
                    start_diag=len(self.diagnostics) if self.diagnostics is not None else 0
                scores = self._score_frame(frame, index, tracks, histories, motion_frame_scale,
                                           patches=patches, prev_poses=prev_poses, gates=gates, signals=signals) if (self.use_motion or self.use_video_clip) else self._score_frame(
                                               frame, index, tracks, histories, motion_frame_scale)
                if stage and self.diagnostics is not None:
                    lookup={t.track_id:t for t in tracks}
                    for ev in self.diagnostics[start_diag:]:
                        t=lookup[ev['track']]
                        ev.update(identity=t.identity,ambiguous=t.ambiguous,filtered=t.filtered_box,
                                  predicted=t.predicted_box,uncertainty=t.uncertainty)
                        if not self.use_video_clip:
                            ev['valid_steps']=sum(self.sample_clock[index]-self.sample_clock[q[0]]<self.window
                                                  for q in histories[t.track_id])
                if approach and scores:
                    factors = approach.update(index * motion_frame_scale / 30,
                                               {key: observed[key] for _, key, _ in scores})
                    scores = [(t, key, risk * factors[key]) for t, key, risk in scores]
                yield index, observed, scores

    @torch.inference_mode()
    def score_video(self, path: Path, *, stride: int = 1, batch_size: int = 4,
                    max_age: int | None = None, start_frame: int = 0,
                    end_frame: int | None = None, sample_hz: float | None = None,
                    include_boxes: bool = False) -> dict:
        """Score a source interval with clip-relative timestamps and optional fixed-rate sampling."""
        if stride < 1 or batch_size < 1:
            raise ValueError("stride and batch_size must be positive")
        if start_frame < 0 or (end_frame is not None and end_frame <= start_frame):
            raise ValueError("video interval must satisfy 0 <= start_frame < end_frame")
        if sample_hz is not None and (stride != 1 or not math.isfinite(sample_hz) or sample_hz <= 0):
            raise ValueError("sample_hz must be positive and cannot be combined with a fixed stride")
        if self.cooperative and sample_hz != 10:
            raise ValueError("cooperative mode expects 10 Hz sampling")
        self.diagnostics = [] if include_boxes and self.cooperative else None
        capture = cv2.VideoCapture(str(path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not 0 < fps < float("inf"):
                raise ValueError(f"video is unreadable or lacks frame timing: {path}")
            sampling_interval = stride if sample_hz is None else max(1.0, fps / sample_hz)
            longest_step = math.ceil(sampling_interval)
            max_age = max(8, 2 * longest_step) if max_age is None else max_age
            if getattr(self,'tracking_stage',None):
                max_age=math.floor(.4*fps)
            if self.cooperative:
                max_age = min(max_age, math.floor(.4 * fps))
            if max_age < longest_step:
                raise ValueError("max_age must be at least one detector sampling interval")
            if start_frame and not capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
                raise ValueError(f"cannot seek to frame {start_frame}: {path}")
            frame_limit = None if end_frame is None else end_frame - start_frame
            frame_count = 0

            def frames():
                nonlocal frame_count
                sample_index = 0
                while frame_limit is None or frame_count < frame_limit:
                    ok, frame = capture.read()
                    if not ok:
                        return
                    index = frame_count
                    frame_count += 1
                    if index == round(sample_index * sampling_interval):
                        sample_index += 1
                        yield index, frame

            scores = []
            boxes = []
            for frame_index, observed, batch in self.score_images(
                frames(), max_age=max_age, batch_size=batch_size,
                motion_frame_scale=1.0 if sample_hz is None else 30.0 / fps,
            ):
                scores.extend(batch)
                if include_boxes:
                    boxes.extend((frame_index, track, observed[track]) for _, track, _ in batch)
        finally:
            capture.release()
        if not frame_count:
            raise ValueError(f"video has no decoded frames: {path}")
        if frame_limit is not None and frame_count != frame_limit:
            raise ValueError(f"video ended before requested frame {end_frame}: {path}")
        trace = {"fps": fps, "frame_count": frame_count, "max_age_frames": max_age, "scores": scores}
        if include_boxes:
            trace["boxes"] = boxes
            if self.diagnostics is not None:
                trace["evidence"] = self.diagnostics
                self.diagnostics = None
            if getattr(self, "camera_shifts", None):
                trace["camera_shifts"] = {str(k): [float(v[0]), float(v[1])] for k, v in self.camera_shifts.items()}
                self.camera_shifts = None
        return trace

    def _score_frame(self, frame, index, tracks, histories,
                     motion_frame_scale: float = 1.0, *, patches=None, prev_poses=None, gates=None, signals=None) -> list[tuple[int, str, float]]:
        observed = [track for track in tracks if track.last_index == index]
        for track in observed:
            track.samples[:] = track.samples[-1:]
        cached_poses = None
        if self.use_video_clip:
            valid_tracks = []
            clocked = {}
            for track in observed:
                wide = crop_square_rgb(frame, track.bbox, scale=2.2, out_size=160)
                tight = crop_square_rgb(frame, track.bbox, scale=1.65, out_size=112)
                r2_wide = crop_square_rgb(frame, track.bbox, scale=2.2, out_size=112)
                if wide is None or tight is None or r2_wide is None:
                    continue
                clip_buf = patches.setdefault(track.track_id, deque(maxlen=VIDEO_CLIP_WINDOW))
                if getattr(self,'tracking_stage',None):
                    clocked[track.track_id] = clocked_clip(
                        clip_buf, self.sample_clock[index], (wide, tight, r2_wide))
                else:
                    clip_buf.append((wide, tight, r2_wide))
                valid_tracks.append(track)
            if not valid_tracks:
                return []
            ready = []
            for track in valid_tracks:
                history = histories.setdefault(track.track_id, deque(maxlen=self.window + 2))
                history.append((index, track.bbox, None))
                valid_count = len(patches[track.track_id]) if clocked else len(history)
                if valid_count >= self.min_length:
                    ready.append(track)
            if not ready:
                return []
            import numpy as np
            wide_batch, tight_batch, r2_batch = [], [], []
            for track in ready:
                seq = clocked[track.track_id][0] if clocked else list(patches[track.track_id])
                if len(seq) < VIDEO_CLIP_WINDOW:
                    seq = [seq[0]] * (VIDEO_CLIP_WINDOW - len(seq)) + seq
                wide_batch.append(np.stack([w for w, _, _ in seq], axis=0))
                tight_batch.append(np.stack([t for _, t, _ in seq], axis=0))
                r2_batch.append(np.stack([r for _, _, r in seq], axis=0))
            embs = self.video_encoder.encode_batch(wide_batch, tight_batch, r2_batch, self.device)
            inputs = embs.unsqueeze(1)
            mask = torch.ones((len(ready), 1), dtype=torch.bool, device=self.device)
            window_logits, frame_logits = self.temporal(inputs, mask)
            anomaly_scores = None
            low_motion_flags = None
            wave_bg_vals = None
            excess_flow_vals = None
        else:
            if self.use_multimodal:
                if self.pose is not None and observed:
                    from drone_rescue.inference.pose import detect
                    cached_poses = list(detect(self.pose, frame))
                    track_poses = match_track_poses({t.track_id: t.bbox for t in observed}, cached_poses)
                else:
                    cached_poses = []
                    track_poses = {}
                valid = []
                for track in observed:
                    patch = motion_patch(frame, track.bbox)
                    crop = crop_target(frame, track.bbox)
                    if patch is None or crop is None:
                        continue
                    previous_index, previous = patches.get(track.track_id, (index, None))
                    gap = (index - previous_index) * motion_frame_scale
                    flow24 = motion_descriptor(patch, previous, gap)
                    patches[track.track_id] = (index, patch)
                    joints = track_poses.get(track.track_id)
                    prev_pi, prev_joints = prev_poses.get(track.track_id, (index, None))
                    pose12 = pose_descriptor(track.bbox, joints, prev_joints, (index - prev_pi) * motion_frame_scale)
                    prev_poses[track.track_id] = (index, joints)
                    valid.append((track, flow24, pose12, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                if not valid:
                    return []
                observed, flow_list, pose_list, rgbs = zip(*valid)
                embs = self.backbone(_normalize_batch(list(rgbs)).to(self.device)).float().cpu().numpy()
                import numpy as np
                appearance = [
                    torch.from_numpy(np.concatenate([fl, po, project_appearance(emb)])).to(self.device)
                    for fl, po, emb in zip(flow_list, pose_list, embs, strict=True)
                ]
            elif self.backbone is not None:
                crops = [(track, crop_target(frame, track.bbox)) for track in observed]
                valid = [(track, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                         for track, crop in crops if crop is not None]
                if not valid:
                    return []
                observed, rgb = zip(*valid)
                appearance = self.backbone(_normalize_batch(rgb).to(self.device))
            elif self.use_motion:
                valid = []
                for track in observed:
                    previous_index, previous = patches.get(track.track_id, (index, None))
                    gap = (index - previous_index) * motion_frame_scale
                    if getattr(self, 'anchored_flow', False):
                        from drone_rescue.temporal.anchored import anchored_descriptor
                        values = anchored_descriptor(frame, track.bbox, previous, gap)
                        if values is None:
                            continue
                        # All current tracks can reference the same decoded image.
                        patch = frame
                    else:
                        patch = motion_patch(frame, track.bbox)
                        if patch is None:
                            continue
                        values = motion_descriptor(patch, previous, gap)
                    patches[track.track_id] = (index, patch)
                    valid.append((track, torch.from_numpy(values).to(self.device)))
                if not valid:
                    return []
                observed, appearance = zip(*valid)
            else:
                appearance = [None] * len(observed)

            ready = []
            for track, feature in zip(observed, appearance, strict=True):
                history = histories.setdefault(track.track_id, deque(maxlen=self.window + 2))
                history.append((index, track.bbox, feature))
                valid_count=len(history)
                if getattr(self,'tracking_stage',None):
                    valid_count=sum(self.sample_clock[index]-self.sample_clock[f]<self.window for f,_,_ in history)
                if valid_count >= self.min_length:
                    ready.append(track)
            if not ready:
                return []

            inputs = torch.zeros((len(ready), self.window, self.feature_dim), device=self.device)
            mask = torch.zeros((len(ready), self.window), dtype=torch.bool, device=self.device)
            for row, track in enumerate(ready):
                frame_ids, bboxes, features = zip(*histories[track.track_id])
                motion_indices = [frame_index * motion_frame_scale for frame_index in frame_ids]
                motion = torch.tensor(kinematics(bboxes, motion_indices)[-self.window:], device=self.device)
                count = len(motion)
                if self.use_multimodal:
                    stacked = torch.stack(features[-self.window:])
                    inputs[row, :count] = torch.cat((stacked[:, :24], motion, stacked[:, 24:]), dim=1)
                else:
                    inputs[row, :count] = (motion if self.backbone is None and not self.use_motion else
                                          torch.cat((torch.stack(features[-self.window:]), motion), dim=1))
                mask[row, :count] = True
                if getattr(self,'tracking_stage',None) and self.use_motion:
                    steps = [self.sample_clock[f] for f in frame_ids[-count:]]
                    offset = max(steps[0],steps[-1]-self.window+1)
                    slots = [f-offset for f in steps if f>=offset]
                    valid = inputs[row,count-len(slots):count].clone()
                    inputs[row].zero_()
                    mask[row].zero_()
                    inputs[row,slots] = valid
                    mask[row,slots] = True
            window_logits, frame_logits = self.temporal(inputs, mask)
            anomaly_scores = None
            low_motion_flags = None
            wave_bg_vals = None
            excess_flow_vals = None
            if self.use_motion and inputs.shape[-1] >= 16:
                w_f = mask.to(inputs.dtype)
                denom = w_f.sum(dim=1).clamp_min(1.0)
                wave_bg_vals = ((inputs[..., 10].clamp_min(0.0) * w_f).sum(dim=1) / denom).cpu().tolist()
                excess_flow_vals = ((inputs[..., 15].clamp_min(0.0) * w_f).sum(dim=1) / denom).cpu().tolist()
            if self.normality is not None and self.use_motion:
                norm_out = self.normality.score(inputs, mask)
                anomaly_scores = norm_out["anomaly"].cpu().tolist()
                low_motion_flags = norm_out["low_motion"].cpu().tolist()
        if self.cooperative:
            last_idx=(mask.long()*torch.arange(mask.shape[1],device=self.device)).amax(1)
            latest = frame_logits[torch.arange(len(ready), device=self.device), last_idx]
            heads = torch.stack((window_logits, latest), 1)
            evidence = (heads / self.temperature).softmax(-1)[:, :, 1].cpu().tolist()
            surface_heads = evidence
            distant_heads = [None] * len(ready)
            if self.aerial is not None:
                far, steps = self.aerial(inputs, mask)
                last = steps[torch.arange(len(ready), device=self.device), last_idx]
                distant = (torch.stack((far, last), 1) / self.aerial_temperature).softmax(-1)[:, :, 1]
                distant_heads = distant.cpu().tolist()
                evidence = [route_heads(t.bbox, s, a)
                            for t, s, a in zip(ready, evidence, distant_heads, strict=True)]
            result = []
            boxes = {t.track_id: t.bbox for t in ready}
            verified = None
            onboard = set()
            if self.reviewer is not None:
                people, = predict_detections(self.reviewer, [frame], confidence=.05, imgsz=960,
                                             device=str(self.device))
                candidates = [(p.bbox, p.confidence) for p in people if p.class_id == 0]
                verified = match_people(boxes, candidates)
                if self.review_scale:
                    # Local-only extra evidence for tiny targets. Project to source coordinates
                    # before matching, so adjacent targets cannot claim the same crop detection.
                    h, w = frame.shape[:2]
                    rois = []
                    for key, (l,t,r,b) in boxes.items():
                        if key in verified or (r-l)*(b-t) >= .08**2:
                            continue
                        cx,cy = (l+r)*w/2, (t+b)*h/2
                        half = max(48., max((r-l)*w,(b-t)*h)*self.review_scale/2)
                        x1, y1 = max(0, int(cx - half)), max(0, int(cy - half))
                        x2, y2 = min(w, math.ceil(cx + half)), min(h, math.ceil(cy + half))
                        if x2 > x1 and y2 > y1:
                            rois.append((x1, y1, x2, y2))
                    for batch in batched(rois, 4):
                        crops = [frame[y:v,x:u] for x,y,u,v in batch]
                        predictions = predict_detections(self.reviewer,crops,confidence=.12,
                                                         imgsz=384, device=str(self.device))
                        for (x,y,u,v),preds in zip(batch,predictions,strict=True):
                            for detection in preds:
                                if detection.class_id == 0:
                                    a,b,c,d = detection.bbox
                                    candidates.append((((x+a*(u-x))/w,(y+b*(v-y))/h,
                                                       (x+c*(u-x))/w,(y+d*(v-y))/h),detection.confidence))
                    if rois and candidates:
                        coords = torch.tensor([list(b) for b,_ in candidates],dtype=torch.float32)
                        keep = nms(coords,torch.tensor([c for _,c in candidates],dtype=torch.float32),.5)
                        verified = match_people(boxes,[candidates[i] for i in keep.tolist()])
                if self.vessel_detector is not None and verified:
                    v_res = self.vessel_detector.predict(
                        [frame], conf=0.20, imgsz=640, classes=list(VESSEL_COCO_CLASSES),
                        device=str(self.device), verbose=False,
                    )[0]
                    vessel_boxes = (
                        [tuple(b.xyxyn[0].tolist()) for b in v_res.boxes]
                        if v_res.boxes is not None else []
                    )
                    filtered = filter_vessel_verified(boxes, verified, vessel_boxes, self.vessel_overlap)
                    onboard = verified - filtered
                    if not getattr(self, "context_only", False):
                        verified = filtered
            if self.pose is not None:
                if cached_poses is None:
                    from drone_rescue.inference.pose import detect
                    cached_poses = list(detect(self.pose, frame))
                raised = match_signals(boxes, cached_poses, require_head=self.require_head)
            stamp = index * motion_frame_scale / 30
            for track, (window, current) in zip(ready, evidence, strict=True):
                if track.track_id not in gates:
                    gates[track.track_id] = make_track_gate(self.confidence, self.temporal_weight)
                decision = gates[track.track_id].update(
                    stamp, track.bbox, track.last_confidence, window, current,
                    verified=None if verified is None else track.track_id in verified)
                risk = decision.risk
                if self.pose is not None:
                    if track.track_id not in signals:
                        signals[track.track_id] = SignalGate()
                    risk = pose_adjusted_risk(signals[track.track_id], stamp, track.track_id in raised,
                                              decision, self.temporal_weight)
                if self.diagnostics is not None:
                    pos = len(result)
                    self.diagnostics.append(dict(frame=index,track=track.track_id,box=track.bbox,
                        time=stamp,confidence=track.last_confidence,surface=surface_heads[pos],
                        vessel=track.track_id in onboard,
                        valid_steps=(len(histories[track.track_id]) if not self.use_video_clip
                                     else (int(sum(clocked[track.track_id][1])) if clocked else len(patches[track.track_id]))),
                        aerial=distant_heads[pos],window=window,latest=current,reason=decision.reason,
                        action=max(0.,decision.action),risk=risk,reliability=decision.reliability,
                        verified=verified is not None and track.track_id in verified,
                        raised=self.pose is not None and track.track_id in raised))
                    if self.use_video_clip and clocked:
                        self.diagnostics[-1]['video_mask'] = clocked[track.track_id][1]
                    if anomaly_scores is not None:
                        self.diagnostics[-1]['anomaly'] = float(anomaly_scores[pos])
                        self.diagnostics[-1]['low_motion'] = bool(low_motion_flags[pos])
                    if wave_bg_vals is not None and excess_flow_vals is not None:
                        self.diagnostics[-1]['wave_bg'] = float(wave_bg_vals[pos])
                        self.diagnostics[-1]['excess_flow'] = float(excess_flow_vals[pos])
                result.append((index, track.track_id, risk))
            return result
        if self.frame_score_weight:
            latest = mask.sum(dim=1) - 1
            frame_logits = frame_logits[torch.arange(len(ready), device=self.device), latest]
            window_logits = torch.lerp(window_logits, frame_logits, self.frame_score_weight)
        tcn_log_odds = ((window_logits[:, 1] - window_logits[:, 0]) / self.temperature).cpu().tolist()
        return [(index, track.track_id, fuse_scores(
                    model_score,
                    detector_log_odds(track.last_confidence, track.samples[-1].class_id,
                                      class_aware=self.class_aware,
                                      temperature=self.detector_temperature),
                    self.fusion_weight).probability)
                for track, model_score in zip(ready, tcn_log_odds, strict=True)]
