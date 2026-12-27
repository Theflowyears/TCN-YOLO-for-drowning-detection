"""Local motion descriptors for a person observed in consecutive video frames."""
from __future__ import annotations

import math

import cv2
import numpy as np


MOTION_APPEARANCE_DIM = 24
MOTION_PROFILE = "local_flow_v1"
POSE_MOTION_DIM = 12
APP_PROJ_DIM = 64
MULTIMODAL_PROFILE = "local_flow_pose_app_v2"
MULTIMODAL_DIM = 32 + POSE_MOTION_DIM + APP_PROJ_DIM
_PROJ_MATRIX = None
_SIZE = 48
_AXIS = np.linspace(-1, 1, _SIZE, dtype=np.float32)
_RADIUS = np.hypot(_AXIS[:, None], _AXIS[None, :])
_INNER = _RADIUS < .56
_OUTER = _RADIUS > .82


def motion_patch(image, box):
    """Sample a person and nearby water with a fixed square field of view."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    size = max((x2 - x1) * w, (y2 - y1) * h)
    if size < 2:
        return None
    center_x, center_y = (x1 + x2) * w / 2, (y1 + y2) * h / 2
    step = size * .87
    patch = cv2.remap(image, np.broadcast_to(_AXIS[None, :] * step + center_x, (_SIZE, _SIZE)),
                      np.broadcast_to(_AXIS[:, None] * step + center_y, (_SIZE, _SIZE)),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), size


def motion_descriptor(current, previous=None, gap=3):
    """Describe movement within the crop after removing the surrounding patch's median flow."""
    image, size = current
    gray = image.astype(np.float32) / 255
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 4
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 4
    edge = np.hypot(sobel_x, sobel_y)
    descriptor = [.04, min(math.log1p(size) / 8, 1), gray[_INNER].mean(), gray[_OUTER].mean(),
                  gray[_INNER].std(), gray[_OUTER].std(), edge[_INNER].mean(), edge[_OUTER].mean()]
    # Subtracting timestamps can turn exactly 0.4 s into 12.00000000000001 ticks.
    if previous is None or gap > 12 + 1e-8:
        return np.asarray(descriptor + [0.] * 16, dtype=np.float32)
    flow = cv2.calcOpticalFlowFarneback(previous[0], image, None, .5, 2, 13, 3, 5, 1.1, 0)
    flow *= 3 / max(gap, 1)
    global_flow = np.median(flow[_OUTER], axis=0)
    dx, dy = (flow - global_flow).transpose(2, 0, 1)
    speed = np.hypot(dx, dy)
    inner_speed, outer_speed = speed[_INNER], speed[_OUTER]
    angle = np.arctan2(dy[_INNER], dx[_INNER])
    histogram, _ = np.histogram(angle, bins=6, range=(-math.pi, math.pi), weights=inner_speed)
    histogram = histogram / max(float(histogram.sum()), 1e-5)
    summary = (inner_speed.mean(), np.quantile(inner_speed, .8), outer_speed.mean(),
               np.quantile(outer_speed, .8), abs(dx[_INNER]).mean(), abs(dy[_INNER]).mean(),
               np.hypot(*global_flow), max(0., inner_speed.mean() - outer_speed.mean()))
    return np.asarray(descriptor + list(np.log1p(summary) / 2) + list(histogram)
                      + [min(gap / 12, 1), 1.], dtype=np.float32)


def _projection_matrix() -> np.ndarray:
    global _PROJ_MATRIX
    if _PROJ_MATRIX is None:
        rng = np.random.default_rng(20261216)
        q, _ = np.linalg.qr(rng.standard_normal((1280, APP_PROJ_DIM)))
        _PROJ_MATRIX = q.astype(np.float32)
    return _PROJ_MATRIX


def project_appearance(vec_1280: np.ndarray) -> np.ndarray:
    """Deterministically project 1280-d MobileNetV2 embeddings to unit-norm 64-d features."""
    arr = np.asarray(vec_1280, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 1280:
        raise ValueError(f"expected 1280-d appearance vector, got {arr.shape[0]}")
    proj = arr @ _projection_matrix()
    norm = float(np.linalg.norm(proj))
    return (proj / max(norm, 1e-6)).astype(np.float32)


def pose_descriptor(box, joints, prev_joints=None, gap: float = 3.0) -> np.ndarray:
    """12-d normalized upper-body pose and arm-motion descriptor for a waterborne person."""
    if joints is None:
        return np.zeros(POSE_MOTION_DIM, dtype=np.float32)
    x1, y1, x2, y2 = map(float, box)
    bw, bh = max(x2 - x1, 1e-4), max(y2 - y1, 1e-4)
    vis = lambda idx: joints[idx][2] >= 0.3
    l_rel = (joints[5][1] - joints[9][1]) / bh if vis(5) and vis(9) else 0.0
    r_rel = (joints[6][1] - joints[10][1]) / bh if vis(6) and vis(10) else 0.0
    head_top = (joints[0][1] - y1) / bh if vis(0) else 0.5
    sh_aspect = abs(joints[5][0] - joints[6][0]) / bw if vis(5) and vis(6) else 0.0
    upper_confs = [float(joints[i][2]) for i in (0, 5, 6, 7, 8, 9, 10)]
    vis_ratio = sum(1 for j in joints if j[2] >= 0.3) / 17.0
    scale = 3.0 / max(float(gap), 1.0)
    l_vy = ((prev_joints[9][1] - joints[9][1]) / bh * scale) if prev_joints is not None and vis(9) and prev_joints[9][2] >= 0.3 else 0.0
    r_vy = ((prev_joints[10][1] - joints[10][1]) / bh * scale) if prev_joints is not None and vis(10) and prev_joints[10][2] >= 0.3 else 0.0
    tilt = (
        abs((joints[5][0] + joints[6][0]) / 2.0 - (joints[11][0] + joints[12][0]) / 2.0) / bw
        if all(vis(i) for i in (5, 6, 11, 12)) else 0.0
    )
    raised = 1.0 if (l_rel > 0.0 or r_rel > 0.0) else 0.0
    vec = np.asarray([
        l_rel, r_rel, head_top, sh_aspect,
        sum(upper_confs) / 7.0, min(upper_confs), vis_ratio,
        max(-3.0, min(3.0, l_vy)), max(-3.0, min(3.0, r_vy)),
        tilt, 1.0, raised,
    ], dtype=np.float32)
    return np.clip(vec, -5.0, 5.0).astype(np.float32)
