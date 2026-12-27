"""Ingest 13 user-provided real drowning videos from Downloads/溺水, extract canonical
(16, 32) motion windows, pre-screen with V5b + ONNX CLIP + YOLO11s, and render numbered
6-strip contact sheets for multimodal visual auto-audit.

Leave Downloads originals untouched. Zero holdout leakage. Does NOT start training.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.tracking.geometry import Detection, iou
from drone_rescue.tracking.v3 import V3TrackManager
from scripts.historical_holdouts import identity, protection
from scripts.train_video_clip_head import load_blocked_groups
from v3_pair import features, motion_patch

SRC_DIR = Path(os.environ.get("DRONE_RESCUE_IMPORT_DIR", "")) if os.environ.get("DRONE_RESCUE_IMPORT_DIR") else None
ACQ = ROOT / "outputs/experiments/dual_v3/acquisition/user_drowning_20261224"
PT_OUT = ROOT / "outputs/experiments/dual_v3/pretraining/user_drowning_20261224"
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
OUT = SUP / "round6_user"
SHEETS = OUT / "sheets"
REVIEW = SUP / "review_r6_user"
STRIPS = REVIEW / "strips"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
TEACHER = ROOT / "outputs/experiments/dual_v3/annotation/teacher"

DET_WEIGHT = ROOT / "outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt"
V5_SURF = ROOT / "outputs/experiments/dual_v5/motion_tcn_v5_surface.pth"
V5_AER = ROOT / "outputs/experiments/dual_v5/motion_tcn_v5_aerial.pth"
EXTRACTOR_VERSION = "v2_highres_gaptolerant"

WATER_PROMPTS = [
    "a person drowning struggling splashing in water or swimming pool",
    "a person floating motionless face down in water",
    "a person swimming normally in a swimming pool or lake or river",
    "a lifeguard rescuing a drowning person in water",
]
NON_WATER_PROMPTS = [
    "a person standing on dry land deck shore or bridge watching",
    "a news anchor talking indoors or in a studio",
    "text slide title card graphic or black screen",
]
VICTIM_PROMPTS = [
    "a panicked drowning victim struggling vertically or splashing in water",
    "a submerged or motionless person drowning in water",
]
RESCUER_PROMPTS = [
    "a lifeguard or rescuer swimming toward someone or pulling them out",
    "a bystander watching from the edge of a pool or river",
]
ALL_PROMPTS = WATER_PROMPTS + NON_WATER_PROMPTS + VICTIM_PROMPTS + RESCUER_PROMPTS
NW = len(WATER_PROMPTS)
NNW = len(NON_WATER_PROMPTS)
NV = len(VICTIM_PROMPTS)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_window(seq: list[tuple]) -> dict | None:
    if len(seq) != 16:
        return None
    frames, boxes, patches, stamps = zip(*seq)
    if any(not (0.04 <= t - s <= 0.45) for s, t in zip(stamps, stamps[1:])):
        return None
    x, m = features(list(zip(stamps, boxes, patches)))
    if not m.all() or not torch.isfinite(x).all():
        return None
    med_h = float(np.median([b[3] - b[1] for b in boxes]))
    return {
        "frames": [int(f) for f in frames],
        "boxes": [[float(v) for v in b] for b in boxes],
        "times": [float(t) for t in stamps],
        "x": x.detach().cpu().float(),
        "view": "surface" if med_h >= 0.05 else "aerial",
    }


def make_crop(frame: np.ndarray, box: list[float], scale: float = 2.2) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) * w / 2.0, (y1 + y2) * h / 2.0
    side = max(56.0, scale * max((x2 - x1) * w, (y2 - y1) * h))
    l = max(0, int(cx - side / 2.0))
    t = max(0, int(cy - side / 2.0))
    r = min(w, int(cx + side / 2.0))
    b = min(h, int(cy + side / 2.0))
    return frame[t:b, l:r] if (r > l and b > t) else frame


def make_letterbox_full(frame: np.ndarray, box: list[float], timestamp: float, out_size: int = 200) -> np.ndarray:
    canvas = np.full((out_size, out_size, 3), (17, 24, 39), dtype=np.uint8)
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return canvas
    ratio = min(out_size / float(w), out_size / float(h))
    nw, nh = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    ox = (out_size - nw) // 2
    oy = (out_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    x1, y1, x2, y2 = box
    px1 = ox + int(round(x1 * nw))
    py1 = oy + int(round(y1 * nh))
    px2 = ox + int(round(x2 * nw))
    py2 = oy + int(round(y2 * nh))
    # Draw slightly enlarged bright yellow-red locator rectangle so tiny targets stand out
    cv2.rectangle(canvas, (max(0, px1 - 2), max(0, py1 - 2)), (min(out_size - 1, px2 + 2), min(out_size - 1, py2 + 2)), (0, 220, 255), 2)
    cv2.rectangle(canvas, (max(0, px1 - 3), max(0, py1 - 3)), (min(out_size - 1, px2 + 3), min(out_size - 1, py2 + 3)), (0, 64, 255), 1)
    cv2.putText(canvas, f"FULL t={timestamp:.1f}s", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def render_strip(
    frames_dict: dict[int, np.ndarray],
    f_idxs: list[int],
    boxes: list[list[float]],
    times: list[float],
    view: str,
    dst: Path,
) -> np.ndarray:
    scale = 3.4 if view == "aerial" else 2.8
    mid_fi = f_idxs[7]
    mid_img = frames_dict.get(mid_fi)
    if mid_img is not None:
        overview = make_letterbox_full(mid_img, boxes[7], times[7], out_size=200)
    else:
        overview = np.zeros((200, 200, 3), dtype=np.uint8)
    tiles = [overview]
    for pos in (0, 5, 10, 15):
        fi = f_idxs[pos]
        img = frames_dict.get(fi)
        if img is None:
            tiles.append(np.zeros((200, 200, 3), dtype=np.uint8))
            continue
        vis = img.copy()
        h, w = vis.shape[:2]
        x1, y1, x2, y2 = boxes[pos]
        cv2.rectangle(vis, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 220, 255), 2)
        crop = make_crop(vis, boxes[pos], scale=scale)
        tile = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"t={times[pos]:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    strip = np.hstack(tiles)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return strip


def init_clip():
    sys.path.insert(0, str(TEACHER / "lib"))
    from tokenizers import Tokenizer
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    text_sess = ort.InferenceSession(str(TEACHER / "text_model_quantized.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    vis_sess = ort.InferenceSession(str(TEACHER / "vision_model_quantized.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(TEACHER / "tokenizer.json"))
    tok.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
    tokens = tok.encode_batch(ALL_PROMPTS)
    arr = {
        "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
        "attention_mask": np.array([t.attention_mask for t in tokens], dtype=np.int64),
    }

    def norm(x: np.ndarray) -> np.ndarray:
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    text_emb = norm(text_sess.run(None, {i.name: arr[i.name] for i in text_sess.get_inputs()})[0])
    prep = json.loads((TEACHER / "preprocessor_config.json").read_text(encoding="utf-8"))
    mean = np.array(prep["image_mean"], dtype=np.float32)
    std = np.array(prep["image_std"], dtype=np.float32)

    def score_crops(bgr_crops: list[np.ndarray]) -> np.ndarray:
        if not bgr_crops:
            return np.zeros((0, len(ALL_PROMPTS)), dtype=np.float32)
        outs = []
        for i in range(0, len(bgr_crops), 16):
            batch = []
            for bgr in bgr_crops[i : i + 16]:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                im = ImageOps.fit(Image.fromarray(rgb), (224, 224), method=Image.Resampling.BICUBIC)
                arr_im = ((np.asarray(im, dtype=np.float32) / 255.0) - mean) / std
                batch.append(arr_im.transpose(2, 0, 1))
            vis_emb = norm(vis_sess.run(None, {"pixel_values": np.stack(batch)})[0])
            outs.append(vis_emb @ text_emb.T)
        return np.vstack(outs)

    return score_crops


def compute_activity_raw(w: dict) -> tuple[float, int]:
    boxes = np.asarray(w["boxes"], dtype=np.float32)
    times = np.asarray(w["times"], dtype=np.float32)
    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-4)
    med_h = float(np.median(h))
    dx = np.diff(cx)
    dy = np.diff(cy)
    path_len = float(np.sum(np.hypot(dx, dy)))
    net_disp = float(np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]))
    in_place_thrash = (path_len / (med_h + 1e-4)) * (1.0 - net_disp / (path_len + 1e-4))
    vertical_bob = (float(np.std(cy)) + float(np.std(h))) / (med_h + 1e-4)
    gap_count = int(np.sum(np.diff(times) > 0.16))
    submerge_gaps = gap_count / 15.0
    activity_raw = in_place_thrash + 2.0 * vertical_bob + 3.0 * submerge_gaps
    return float(activity_raw), gap_count


def extract_video(row: dict, det_model, device: torch.device, max_sampled: int = 3000) -> tuple[list[dict], Path]:
    PT_OUT.mkdir(parents=True, exist_ok=True)
    pt_path = PT_OUT / f"{row['stem']}.pt"
    if pt_path.is_file() and pt_path.stat().st_size > 200:
        td = torch.load(pt_path, map_location="cpu", weights_only=False)
        key = td.get("key", {}) if isinstance(td, dict) else {}
        if key.get("source") == row["sha256"] and key.get("extractor_version") == EXTRACTOR_VERSION:
            return td.get("windows", []), pt_path

    cap = cv2.VideoCapture(row["path"])
    if not cap.isOpened():
        return [], pt_path
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not (5.0 <= fps <= 120.0):
        fps = 30.0
    step = max(1, round(fps / 10.0))

    tracker = V3TrackManager(fps / step, "K5", max_area_ratio=4.5)
    buf = []
    tracks: dict[int, list[tuple]] = defaultdict(list)
    windows: list[dict] = []
    last_thumb = None

    def _flush() -> None:
        nonlocal last_thumb
        if not buf:
            return
        preds = det_model.predict([im for _, _, im in buf], imgsz=1280, classes=[0], conf=0.06, device=device, verbose=False)
        for (fi, ts, im), pred in zip(buf, preds, strict=True):
            dets = []
            if pred.boxes is not None and len(pred.boxes) > 0:
                dets = [Detection(0, tuple(b), float(c)) for b, c in zip(pred.boxes.xyxyn.tolist(), pred.boxes.conf.tolist())]
            strong_dets = [d for d in dets if d.confidence >= 0.14]
            weak_dets = [d for d in dets if 0.06 <= d.confidence < 0.14]
            current = tracker.update(strong_dets, fi, low_confidence=weak_dets, timestamp=ts, frame=im)
            thumb = cv2.cvtColor(cv2.resize(im, (48, 32)), cv2.COLOR_BGR2GRAY)
            if last_thumb is not None and cv2.absdiff(last_thumb, thumb).mean() > 55:
                tracks.clear()
            last_thumb = thumb
            for tr in current:
                if tr.last_index != fi:
                    continue
                b = tr.bbox
                if sum(iou(b, d.bbox) > 0.15 for d in dets) < 1:
                    continue
                patch = motion_patch(im, b)
                if patch is None:
                    continue
                k = tr.track_id
                tracks[k].append((fi, b, patch, ts))
            for k in list(tracks):
                if ts - tracks[k][-1][3] > 0.45:
                    del tracks[k]
            for k in sorted(list(tracks)):
                if len(tracks[k]) >= 16:
                    w = build_window(tracks[k][:16])
                    if w is not None:
                        w["track"] = int(k)
                        windows.append(w)
                    tracks[k] = tracks[k][8:]
        buf.clear()

    try:
        fi = 0
        sampled = 0
        while sampled < max_sampled:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if fi % step == 0:
                buf.append((fi, fi / fps, frame))
                sampled += 1
                if len(buf) >= 8:
                    _flush()
            fi += 1
        _flush()
    finally:
        cap.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    torch.save(
        {
            "key": {
                "source": row["sha256"],
                "detector": "yolo26m_v8_dual768_s2",
                "tracker": "K5",
                "extractor_version": EXTRACTOR_VERSION,
            },
            "diagnostic_only": True,
            "windows": windows,
        },
        pt_path,
    )
    return windows, pt_path


def decode_selected(video_path: str, needed: list[int]) -> dict[int, np.ndarray]:
    decoded: dict[int, np.ndarray] = {}
    if not needed:
        return decoded
    cap = cv2.VideoCapture(video_path)
    try:
        last = -1
        for fi in sorted(set(needed)):
            if last < 0 or fi - last > 60:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            else:
                for _ in range(last + 1, fi):
                    cap.grab()
            ok, frame = cap.read()
            if ok and frame is not None:
                decoded[fi] = frame
            last = fi
    finally:
        cap.release()
    return decoded


def main() -> None:
    from ultralytics import YOLO

    ACQ.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    SHEETS.mkdir(parents=True, exist_ok=True)
    STRIPS.mkdir(parents=True, exist_ok=True)
    for stale in list(STRIPS.glob("*.jpg")) + list(SHEETS.glob("*.jpg")):
        stale.unlink(missing_ok=True)

    # Strict holdout protection
    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    blk_g = set(load_blocked_groups()) | set(prot["group"])
    diag_shas = {
        json.loads(l)["video_sha256"].lower()
        for l in (CAT / "val_video_diagnostic.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("video_sha256")
    }
    blk_h = {h.lower() for h in prot["hash"]} | diag_shas
    existing_raw_shas = {
        json.loads(l)["sha256"].lower()
        for l in (CAT / "train_video_raw_inventory.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("sha256")
    }

    # 1. Copy to ASCII stems and build manifest
    if SRC_DIR is None or not SRC_DIR.is_dir():
        raise FileNotFoundError(
            "Set DRONE_RESCUE_IMPORT_DIR to the local video directory before running this ingest script."
        )
    src_files = sorted(p for p in SRC_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".avi", ".webm"))
    manifest = []
    for idx, src in enumerate(src_files, start=1):
        stem = f"ud_{idx:02d}"
        dst = ACQ / f"{stem}{src.suffix.lower()}"
        src_sha = sha256_file(src)
        if src_sha in blk_h:
            raise ValueError(f"Holdout overlap on user video: {src.name}")
        if not (dst.is_file() and sha256_file(dst) == src_sha):
            shutil.copy2(src, dst)
        grp = f"user_drowning:{stem}"
        assert identity(grp) not in blk_g
        manifest.append({
            "stem": stem,
            "path": str(dst.resolve()),
            "sha256": src_sha,
            "bytes": dst.stat().st_size,
            "source_group": grp,
            "original_name": src.name,
            "already_in_raw_inventory": src_sha in existing_raw_shas,
            "origin": "user_provided_20261224",
            "blind": False,
        })
    (ACQ / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Copied/verified {len(manifest)} user videos under {ACQ}", flush=True)

    # 2. Extract canonical (16, 32) windows & pre-screen (NO YOLO11s filter for R6 manual triage)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    det_model = YOLO(str(DET_WEIGHT))
    surf_m, _ = load_tcn_checkpoint(V5_SURF, device=device)
    aer_m, _ = load_tcn_checkpoint(V5_AER, device=device)
    score_crops = init_clip()

    all_passed: list[dict] = []
    sheet_entries: list[tuple[dict, np.ndarray]] = []
    stats = Counter()

    for vi, row in enumerate(manifest, start=1):
        wins, pt_path = extract_video(row, det_model, device, max_sampled=3000)
        if not wins:
            stats["videos_no_windows"] += 1
            print(f"[{vi}/{len(manifest)}] {row['stem']}: 0 raw windows", flush=True)
            continue

        # Score with V5b
        probs = np.zeros(len(wins), dtype=np.float32)
        for vw, mod in (("surface", surf_m), ("aerial", aer_m)):
            idxs = [i for i, w in enumerate(wins) if w["view"] == vw]
            if not idxs:
                continue
            xs = torch.stack([wins[i]["x"] for i in idxs])
            outs = []
            with torch.no_grad():
                for i in range(0, len(xs), 64):
                    bx = xs[i : i + 64].to(device)
                    bm = torch.ones((len(bx), 16), dtype=torch.bool, device=device)
                    wl, _ = mod(bx, bm)
                    outs.append(torch.softmax(wl, dim=-1)[:, 1].cpu().numpy())
            for ii, p in zip(idxs, np.concatenate(outs), strict=True):
                probs[ii] = float(p)

        # Kinematic drowning-activity cues per window
        act_raw = np.zeros(len(wins), dtype=np.float32)
        gap_counts = np.zeros(len(wins), dtype=np.int32)
        for i, w in enumerate(wins):
            ar, gc = compute_activity_raw(w)
            act_raw[i] = ar
            gap_counts[i] = gc
        p90 = float(np.percentile(act_raw, 90)) if len(act_raw) else 1.0
        act_norm = np.clip(act_raw / max(p90, 1e-4), 0.0, 1.5)
        pre_scores = 0.45 * probs + 0.55 * np.minimum(act_norm, 1.0)

        t_starts = np.array([w["times"][0] for w in wins], dtype=np.float64)
        min_t, max_t = float(t_starts.min()), float(t_starts.max())
        span_t = max(max_t - min_t, 1e-4)

        def quartile_of(t: float) -> int:
            return min(3, max(0, int(((t - min_t) / span_t) * 4.0)))

        # Pre-selection before CLIP & decoding: up to 64 per video, spread across all 4 time quartiles
        q_buckets: dict[int, list[int]] = defaultdict(list)
        for i in range(len(wins)):
            q_buckets[quartile_of(float(t_starts[i]))].append(i)

        pick_pre: list[int] = []
        used_pre: set[int] = set()
        for q in range(4):
            q_idxs = sorted(q_buckets[q], key=lambda i: (-float(pre_scores[i]), wins[i]["frames"][0]))
            q_chosen: list[int] = []
            seen_tr: set[int] = set()
            # First pass: best window per distinct track in this quartile
            for i in q_idxs:
                if len(q_chosen) >= 16:
                    break
                tr = wins[i]["track"]
                if tr in seen_tr:
                    continue
                q_chosen.append(i)
                seen_tr.add(tr)
            # Second pass: spaced >= 2.0s apart on the same track
            if len(q_chosen) < 16:
                tr_times: dict[int, list[float]] = defaultdict(list)
                for i in q_chosen:
                    tr_times[wins[i]["track"]].append(float(t_starts[i]))
                for i in q_idxs:
                    if len(q_chosen) >= 16:
                        break
                    if i in q_chosen:
                        continue
                    tr = wins[i]["track"]
                    t0 = float(t_starts[i])
                    if all(abs(t0 - prev_t) >= 2.0 for prev_t in tr_times[tr]):
                        q_chosen.append(i)
                        tr_times[tr].append(t0)
            for i in q_chosen:
                if i not in used_pre:
                    pick_pre.append(i)
                    used_pre.add(i)
        if len(pick_pre) < 64:
            rest = sorted((i for i in range(len(wins)) if i not in used_pre), key=lambda i: (-float(pre_scores[i]), wins[i]["frames"][0]))
            pick_pre.extend(rest[: 64 - len(pick_pre)])

        needed = sorted({wins[i]["frames"][pos] for i in pick_pre for pos in (0, 5, 7, 10, 15)})
        decoded = decode_selected(row["path"], needed)

        crops, c_idxs = [], []
        for i in pick_pre:
            fi = wins[i]["frames"][7]
            if fi in decoded:
                crops.append(make_crop(decoded[fi], wins[i]["boxes"][7], scale=2.2))
                c_idxs.append(i)
        sims = score_crops(crops)
        sims_map = {i: sims[j] for j, i in enumerate(c_idxs)}

        v_cands: list[dict] = []
        for i in pick_pre:
            w = wins[i]
            s = sims_map.get(i)
            if s is None:
                continue
            water_sc = float(np.max(s[:NW]))
            non_water_sc = float(np.max(s[NW : NW + NNW]))
            w_margin = water_sc - non_water_sc
            vic_sc = float(np.max(s[NW + NNW : NW + NNW + NV]))
            res_sc = float(np.max(s[NW + NNW + NV :]))
            vr_margin = vic_sc - res_sc
            if w_margin < -0.10:
                stats["rejected_non_water"] += 1
                continue

            rank_sc = 0.35 * float(probs[i]) + 0.45 * float(min(act_norm[i], 1.0)) + 0.20 * vr_margin
            wid = f"r6_{row['stem']}_t{w['track']}_f{w['frames'][0]}"
            v_cands.append({
                "window_id": wid,
                "stem": row["stem"],
                "sha256": row["sha256"],
                "video_path": row["path"],
                "pt_cache": str(pt_path.relative_to(ROOT).as_posix()),
                "win_idx_in_pt": i,
                "canonical_group": row["source_group"],
                "title": row["original_name"],
                "view": w["view"],
                "track": w["track"],
                "frames": w["frames"],
                "boxes": w["boxes"],
                "t_start": round(float(w["times"][0]), 2),
                "t_end": round(float(w["times"][-1]), 2),
                "activity_score": round(float(act_raw[i]), 4),
                "submerge_gaps": int(gap_counts[i]),
                "person_hits": -1,
                "water_margin": round(w_margin, 5),
                "victim_rescuer_margin": round(vr_margin, 5),
                "tcn_distress_prob": round(float(probs[i]), 5),
                "rank_score": round(float(rank_sc), 5),
                "passed_checks": True,
                "tier": "B_r6_user_candidate",
                "provisional_label": None,
                "pending_visual_confirm": True,
                "blind": False,
            })

        # Keep up to 20 diverse candidates per video, spread across all 4 time quartiles (up to 5/quartile)
        qc_buckets: dict[int, list[dict]] = defaultdict(list)
        for r in v_cands:
            qc_buckets[quartile_of(float(r["t_start"]))].append(r)

        chosen: list[dict] = []
        chosen_ids: set[str] = set()
        chosen_tr_times: dict[int, list[float]] = defaultdict(list)

        for q in range(4):
            q_list = sorted(qc_buckets[q], key=lambda r: (-r["rank_score"], r["window_id"]))
            q_picked = 0
            for r in q_list:
                if q_picked >= 5:
                    break
                if all(abs(r["t_start"] - prev_t) >= 2.0 for prev_t in chosen_tr_times[r["track"]]):
                    chosen.append(r)
                    chosen_ids.add(r["window_id"])
                    chosen_tr_times[r["track"]].append(r["t_start"])
                    q_picked += 1

        if len(chosen) < 20:
            rest_cands = sorted((r for r in v_cands if r["window_id"] not in chosen_ids), key=lambda r: (-r["rank_score"], r["window_id"]))
            for r in rest_cands:
                if len(chosen) >= 20:
                    break
                if all(abs(r["t_start"] - prev_t) >= 2.0 for prev_t in chosen_tr_times[r["track"]]):
                    chosen.append(r)
                    chosen_ids.add(r["window_id"])
                    chosen_tr_times[r["track"]].append(r["t_start"])

        chosen.sort(key=lambda r: (r["t_start"], r["window_id"]))

        for r in chosen:
            w = wins[r["win_idx_in_pt"]]
            strip = render_strip(decoded, w["frames"], w["boxes"], w["times"], r["view"], STRIPS / f"{r['window_id']}.jpg")
            all_passed.append(r)
            sheet_entries.append((r, strip))
        stats["total_raw_windows"] += len(wins)
        t_rng = f"{chosen[0]['t_start']:.1f}..{chosen[-1]['t_start']:.1f}s" if chosen else "none"
        print(f"[{vi}/{len(manifest)}] {row['stem']}: {len(wins)} raw -> {len(v_cands)} passed -> {len(chosen)} selected ({t_rng})", flush=True)

    # Write JSONL
    with (OUT / "user_windows.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in all_passed:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    # Compose numbered 6-strip contact sheets (800 x 1344) for cache-clean visual auditing
    per_sheet = 6
    sheet_paths = []
    for s_idx in range(0, len(sheet_entries), per_sheet):
        chunk = sheet_entries[s_idx : s_idx + per_sheet]
        rows_img = []
        for offset, (r, strip) in enumerate(chunk, start=1):
            g_idx = s_idx + offset
            hdr = np.full((24, strip.shape[1], 3), (30, 41, 59), dtype=np.uint8)
            label = f"[#{g_idx:02d}] {r['window_id']} | {r['view']} | f{r['frames'][0]}..{r['frames'][15]} | tcn={r['tcn_distress_prob']:.2f} | w={r['water_margin']:.2f}"
            cv2.putText(hdr, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            rows_img.append(np.vstack([hdr, strip]))
        sheet = np.vstack(rows_img)
        sp = SHEETS / f"sheet_{s_idx // per_sheet + 1:02d}.jpg"
        cv2.imwrite(str(sp), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        sheet_paths.append(str(sp.relative_to(ROOT).as_posix()))

    summary = {
        "schema_version": "2.0",
        "extractor_version": EXTRACTOR_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "videos_ingested": len(manifest),
        "already_in_raw_inventory": sum(1 for m in manifest if m["already_in_raw_inventory"]),
        "total_selected_windows": len(all_passed),
        "selected_by_view": dict(Counter(r["view"] for r in all_passed)),
        "selected_by_video": dict(Counter(r["stem"] for r in all_passed)),
        "time_range_by_video": {
            stem: [
                min(r["t_start"] for r in all_passed if r["stem"] == stem),
                max(r["t_end"] for r in all_passed if r["stem"] == stem),
            ]
            for stem in sorted({r["stem"] for r in all_passed})
        },
        "sheets_count": len(sheet_paths),
        "sheets": sheet_paths,
        "stats": dict(stats),
        "holdout_overlap": 0,
        "free_gib": round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2),
        "blind": False,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
