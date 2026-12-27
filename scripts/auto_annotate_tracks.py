"""Automatically pre-annotate video tracks and mine sparse consensus detection frames."""
import argparse
import base64
from collections import Counter, defaultdict
from hashlib import file_digest
import html
import json
import math
from pathlib import Path
from statistics import median
import sys
import time

import cv2
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from drone_rescue.inference.cooperation import ApproachGate, match_signals
from drone_rescue.inference.joint import predict_detections, predict_tiled
from drone_rescue.inference.pose import detect as detect_pose
from drone_rescue.temporal.motion import motion_descriptor, motion_patch
from drone_rescue.tracking.geometry import Detection, centroid, iou
from drone_rescue.tracking.tracker import TrackManager
from scripts.historical_holdouts import protection
from scripts.triage_local_dvids import BLIND_CANDIDATES

AERIAL_KEYWORDS = ("aerial", "helicopter", "hoist", "air-crew", "aircrew", "vertical", "uav", "drone", "over-water")
DRILL_KEYWORDS = (
    "rescue", "drown", "survival", "distress", "mciws", "extract", "lifesav", "life-saving",
    "swimmer", "watercraft", "safety", "hoist", "swift-water", "vertical-surface", "emergency", "passive-victim",
)


def enforce_blind_isolation(entries: list[dict], blind_ids: frozenset[str] = BLIND_CANDIDATES) -> None:
    for row in entries:
        stem = Path(row["path"]).stem.casefold()
        if stem in blind_ids:
            raise ValueError(f"blind test candidate forbidden in training pool: {stem}")


def classify_view(meta: dict, boxes: list[tuple[float, float, float, float]]) -> str:
    if meta.get("is_malta"):
        return "aerial"
    text = (meta.get("source") or "").lower()
    if any(k in text for k in AERIAL_KEYWORDS):
        return "aerial"
    scales = [math.sqrt(max(0.0, (x2 - x1) * (y2 - y1))) for x1, y1, x2, y2 in boxes]
    return "aerial" if scales and median(scales) < 0.08 else "surface"


def classify_track_role(signals: dict, meta: dict, *, view: str = "surface", strict_rescuer: bool = False) -> tuple[str, int | None]:
    if meta.get("is_malta") or (meta.get("group") or "").startswith("malta:"):
        return "control", 0
    if signals["approach_penalized"]:
        if strict_rescuer and signals["net_displacement_scales"] < 1.2:
            return "ambiguous", None
        return "control_rescuer", 0
    text = (meta.get("source") or "").lower()
    has_drill = any(k in text for k in DRILL_KEYWORDS)
    flow_thr = 0.22 if (strict_rescuer and view == "aerial") else 0.35
    if (has_drill and signals["net_displacement_scales"] < 1.2
            and (signals["raised_ratio"] >= 0.25 or signals["flow_energy"] >= flow_thr)):
        return "auto_drill_active", 1
    if signals["net_displacement_scales"] >= 2.0 and signals["raised_ratio"] < 0.10:
        return "control_swim", 0
    return "ambiguous", None


def reclassify_tracks(tracks: list[dict], *, strict_rescuer: bool = True) -> tuple[list[dict], list[dict]]:
    """Re-apply track role classification without mutating provenance or audit_tier."""
    accepted, ambiguous = [], []
    for tr in tracks:
        role, label = classify_track_role(tr["signals"], tr, view=tr["view"], strict_rescuer=strict_rescuer)
        updated = dict(tr, role=role, label=label, reviewed=False, audit_tier="auto_high_conf")
        (ambiguous if label is None else accepted).append(updated)
    return accepted, ambiguous


def consensus_boxes(preds_a: list[Detection], preds_b: list[Detection], *, min_conf: float = 0.35, min_iou: float = 0.55):
    """Require 1-to-1 agreement on every strong box with no unmatched high-conf box."""
    a = [d for d in preds_a if d.class_id == 0 and d.confidence >= min_conf]
    b = [d for d in preds_b if d.class_id == 0 and d.confidence >= min_conf]
    if not a or len(a) != len(b):
        return None
    used = set()
    merged = []
    for da in a:
        best_j, best_v = None, 0.0
        for j, db in enumerate(b):
            if j in used:
                continue
            v = iou(da.bbox, db.bbox)
            if v > best_v:
                best_j, best_v = j, v
        if best_j is None or best_v < min_iou:
            return None
        used.add(best_j)
        x1, y1, x2, y2 = [(u + v) / 2.0 for u, v in zip(da.bbox, b[best_j].bbox)]
        merged.append((x1, y1, x2, y2))
    return merged


def sample_anchors(observations: list[dict], step_sec: float = 0.25) -> list[list[float]]:
    anchors = []
    last_t = -float("inf")
    for obs in observations:
        t = obs["time"]
        if t - last_t + 1e-6 >= step_sec or obs is observations[-1]:
            if anchors and t <= anchors[-1][0]:
                continue
            x1, y1, x2, y2 = [min(1.0, max(0.0, float(v))) for v in obs["box"]]
            if x2 > x1 and y2 > y1:
                anchors.append([round(t, 4), round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)])
                last_t = t
    return anchors


def load_training_sources() -> list[dict]:
    inv = json.loads((ROOT / "outputs/experiments/joint_1215/dvids_triage/inventory.json").read_text(encoding="utf-8"))
    entries = []
    for row in inv["rows"]:
        if row["bucket"] == "train_candidate":
            entries.append(dict(
                path=row["path"], sha256=row["sha256"], group=row["group"],
                source=row["source"], license=row["rights"], is_malta=False,
            ))
    for vid in ("1009583", "876595"):
        side = json.loads((ROOT / f"data/external/rescue_v2_candidates/dvids/{vid}.mp4.json").read_text(encoding="utf-8"))
        entries.append(dict(
            path=str(ROOT / f"data/external/rescue_v2_candidates/dvids/{vid}.mp4"),
            sha256=side["sha256"], group=f"dvids:{vid}", source=side["source"],
            license=side["license"], is_malta=False,
        ))
    for p in sorted((ROOT / "data/external/rescue_v2_candidates/malta/30m").glob("*.MP4")):
        side = json.loads(p.with_name(p.name + ".json").read_text(encoding="utf-8"))
        entries.append(dict(
            path=str(p), sha256=side["sha256"], group=f"malta:{p.stem}",
            source=side.get("member", p.name), license=side["license"], is_malta=True,
        ))
    enforce_blind_isolation(entries)
    return entries


def load_blind_sources() -> list[dict]:
    inv = json.loads((ROOT / "outputs/experiments/joint_1215/dvids_triage/inventory.json").read_text(encoding="utf-8"))
    return [
        dict(path=row["path"], sha256=row["sha256"], group=row["group"], source=row["source"], license=row["rights"], is_malta=False)
        for row in inv["rows"] if row["bucket"] == "blind_test_candidate"
    ]


def process_video(entry: dict, m1, m2=None, m3=None, pose_sess=None, *, device="cuda:0", sleep=0.01,
                  mine_dir: Path | None = None, max_mined: int = 80, imgsz: int = 640, strict_rescuer: bool = False) -> tuple[list[dict], list[dict], list[str]]:
    path = Path(entry["path"])
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"sha256 mismatch: {path}")
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps <= 0 or total < 1:
        cap.release()
        raise ValueError(f"unreadable video {path}")
    interval = max(1.0, fps / 10.0)
    max_age = min(14, max(2, math.floor(0.4 * fps)))
    manager = TrackManager(max_age=max_age, min_hits=1, max_area_ratio=3.0)
    approach = ApproachGate()
    obs_by_track = defaultdict(list)
    patches = {}
    approach_hits = Counter()
    mined_paths = []
    mined_pos = mined_empty = 0
    last_mined_t = -float("inf")
    next_idx = 0.0
    frame_idx = 0
    try:
        while frame_idx < total:
            ok = cap.grab()
            if not ok:
                break
            if frame_idx < round(next_idx):
                frame_idx += 1
                continue
            next_idx += interval
            ok, frame = cap.retrieve()
            if not ok:
                frame_idx += 1
                continue
            t = frame_idx / fps
            dets = predict_tiled(lambda views: predict_detections(m1, views, confidence=0.06, imgsz=imgsz, device=device), [frame], grid=2)[0]
            strong = [d for d in dets if d.confidence >= 0.18]
            weak = tuple(d for d in dets if d.confidence < 0.18)
            tracks = manager.update(strong, frame_idx, low_confidence=weak)
            active = {tr.track_id: tr for tr in tracks if tr.last_index == frame_idx}
            if active:
                factors = approach.update(t, {k: tr.bbox for k, tr in active.items()})
                for k, f_val in factors.items():
                    if f_val < 0.9:
                        approach_hits[k] += 1
                raised = set()
                if pose_sess is not None:
                    raised = match_signals({k: tr.bbox for k, tr in active.items()}, list(detect_pose(pose_sess, frame)))
                for k, tr in active.items():
                    patch = motion_patch(frame, tr.bbox)
                    flow_e = 0.0
                    if patch is not None:
                        prev_i, prev_p = patches.get(k, (frame_idx, None))
                        gap = max(1.0, (frame_idx - prev_i) * 30.0 / fps)
                        desc = motion_descriptor(patch, prev_p, gap)
                        flow_e = float(desc[8]) if prev_p is not None else 0.0
                        patches[k] = (frame_idx, patch)
                    obs_by_track[k].append(dict(
                        frame=frame_idx, time=t, box=tr.bbox, conf=tr.last_confidence,
                        strong=tr.last_confidence >= 0.18, raised=k in raised, flow=flow_e,
                    ))
            if mine_dir is not None and len(mined_paths) < max_mined and t - last_mined_t >= 2.0:
                dets2 = predict_tiled(lambda views: predict_detections(m2, views, confidence=0.12, imgsz=640, device=device), [frame], grid=2)[0]
                agreed = consensus_boxes(dets, dets2)
                stem = f"{path.stem}_{frame_idx:06d}"
                if agreed and mined_pos < max_mined - 15:
                    img_p = mine_dir / "images" / f"{stem}.jpg"
                    lbl_p = mine_dir / "labels" / f"{stem}.txt"
                    cv2.imwrite(str(img_p), frame)
                    lbl_p.write_text("".join(
                        f"0 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}\n" for x1, y1, x2, y2 in agreed
                    ), encoding="utf-8")
                    mined_paths.append(str(img_p.resolve().as_posix()))
                    mined_pos += 1
                    last_mined_t = t
                elif not dets and not dets2 and mined_empty < 15:
                    dets3 = predict_tiled(lambda views: predict_detections(m3, views, confidence=0.12, imgsz=640, device=device), [frame], grid=2)[0]
                    if not [d for d in dets3 if d.class_id == 0]:
                        img_p = mine_dir / "images" / f"{stem}.jpg"
                        lbl_p = mine_dir / "labels" / f"{stem}.txt"
                        cv2.imwrite(str(img_p), frame)
                        lbl_p.write_text("", encoding="utf-8")
                        mined_paths.append(str(img_p.resolve().as_posix()))
                        mined_empty += 1
                        last_mined_t = t
            if sleep > 0:
                time.sleep(sleep)
            frame_idx += 1
    finally:
        cap.release()

    accepted, ambiguous = [], []
    for k, obs in sorted(obs_by_track.items()):
        if len(obs) < 16 or obs[-1]["time"] - obs[0]["time"] < 1.5:
            continue
        strong_ratio = sum(o["strong"] for o in obs) / len(obs)
        if strong_ratio < 0.60:
            continue
        boxes = [o["box"] for o in obs]
        scales = [math.sqrt(max(0.0, (b[2] - b[0]) * (b[3] - b[1]))) for b in boxes]
        med_scale = max(1e-4, median(scales))
        c_start, c_end = centroid(boxes[0]), centroid(boxes[-1])
        disp = math.hypot(c_end[0] - c_start[0], c_end[1] - c_start[1]) / med_scale
        sig = dict(
            approach_penalized=approach_hits[k] >= 3,
            net_displacement_scales=round(disp, 3),
            raised_ratio=round(sum(o["raised"] for o in obs) / len(obs), 3),
            flow_energy=round(median(o["flow"] for o in obs), 4),
            strong_ratio=round(strong_ratio, 3),
        )
        view = classify_view(entry, boxes)
        role, label = classify_track_role(sig, entry, view=view, strict_rescuer=strict_rescuer)
        anchors = sample_anchors(obs)
        if len(anchors) < 4:
            continue
        rec = dict(
            path=entry["path"], sha256=entry["sha256"], source=entry["source"], license=entry["license"],
            group=entry["group"], video=path.stem, split="train", role=role, label=label, view=view,
            reviewed=False, audit_tier="auto_high_conf", auto_proposal=True,
            signals=sig, anchors=anchors,
        )
        if label is None:
            ambiguous.append(rec)
        else:
            accepted.append(rec)
    return accepted, ambiguous, mined_paths


def render_tracks_html(title: str, tracks: list[dict]) -> str:
    rows = []
    for tr in tracks[:150]:
        cap = cv2.VideoCapture(tr["path"])
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        imgs = []
        for idx in sorted({0, len(tr["anchors"]) // 3, 2 * len(tr["anchors"]) // 3, len(tr["anchors"]) - 1}):
            t, x1, y1, x2, y2 = tr["anchors"][idx]
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
            ok, frame = cap.read()
            if ok:
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 215, 255), 2)
                thumb = cv2.resize(frame, (240, max(1, round(h * 240 / w))), interpolation=cv2.INTER_AREA)
                _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 72])
                uri = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
                imgs.append(f'<img src="{uri}" loading="lazy">')
        cap.release()
        rows.append(
            f'<div class="card"><p><b>{html.escape(tr["group"])}</b> · view={tr["view"]} · role={tr["role"]} · {html.escape(json.dumps(tr["signals"]))}</p>'
            f'<div class="strip">{"".join(imgs)}</div></div>'
        )
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        "<style>body{font-family:system-ui;background:#0f172a;color:#e2e8f0;margin:20px}"
        ".card{background:#1e293b;padding:10px;margin-bottom:10px;border-radius:8px}"
        ".strip{display:flex;gap:8px;flex-wrap:wrap}img{width:240px;border-radius:4px}</style></head><body>"
        f"<h1>{html.escape(title)} ({len(tracks)} tracks)</h1>{''.join(rows)}</body></html>"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1216/auto_tracks")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--vram-fraction", type=float, default=0.30)
    p.add_argument("--sleep", type=float, default=0.01)
    p.add_argument("--low-priority", action="store_true")
    p.add_argument("--blind-proposals-only", action="store_true")
    p.add_argument("--detector", type=Path, default=None)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--no-mine", action="store_true")
    p.add_argument("--strict-rescuer", action="store_true")
    p.add_argument("--skip-malta", action="store_true")
    p.add_argument("--video-ids", default="", help="Optional comma-separated video stems to filter")
    args = p.parse_args()

    if args.low_priority:
        try:
            psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
        except (psutil.Error, OSError, AttributeError):
            pass
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    torch.set_num_threads(2)

    entries = load_blind_sources() if args.blind_proposals_only else load_training_sources()
    if args.skip_malta:
        entries = [e for e in entries if not e.get("is_malta")]
    if args.video_ids.strip():
        keep_ids = {s.strip().casefold() for s in args.video_ids.split(",") if s.strip()}
        entries = [e for e in entries if Path(e["path"]).stem.casefold() in keep_ids]
    hist = protection(ROOT / "outputs/joint", entries)
    if hist["missing"] or hist["excluded"]:
        raise ValueError(f"historical holdout overlap: {hist}")

    import onnxruntime as ort
    from ultralytics import YOLO
    det_path = args.detector or (ROOT / "outputs/experiments/joint_1215/yolo11s_v2/detector/weights/best.pt")
    m1 = YOLO(str(det_path))
    m2 = None if (args.blind_proposals_only or args.no_mine) else YOLO(str(ROOT / "outputs/experiments/rescue_v2_1212/balanced/detector/weights/best.pt"))
    m3 = None if (args.blind_proposals_only or args.no_mine) else YOLO(str(ROOT.parent / "drone-rescue-detection/weights/pretrained/yolo11s.pt"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    pose_sess = ort.InferenceSession(str(ROOT / "weights/pretrained/yolo11n-pose.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    args.out.mkdir(parents=True, exist_ok=True)
    do_mine = not (args.blind_proposals_only or args.no_mine)
    mine_dir = (args.out / "mined_frames") if do_mine else None
    if mine_dir is not None:
        (mine_dir / "images").mkdir(parents=True, exist_ok=True)
        (mine_dir / "labels").mkdir(parents=True, exist_ok=True)

    all_acc, all_amb, all_mined = [], [], []
    with torch.inference_mode():
        for entry in entries:
            acc, amb, mined = process_video(
                entry, m1, m2, m3, pose_sess, device=args.device, sleep=args.sleep,
                mine_dir=mine_dir if (do_mine and len(all_mined) < 1500) else None,
                imgsz=args.imgsz, strict_rescuer=args.strict_rescuer,
            )
            all_acc.extend(acc)
            all_amb.extend(amb)
            all_mined.extend(mined)
            print(entry["group"], f"accepted={len(acc)} ambiguous={len(amb)} mined={len(mined)}", flush=True)

    if args.blind_proposals_only:
        proposals = [dict(r, split="test", label=None) for r in all_acc + all_amb]
        (args.out / "proposals.json").write_text(json.dumps(proposals, indent=2), encoding="utf-8")
        (args.out / "index.html").write_text(render_tracks_html("Blind Test Candidate Proposals", proposals), encoding="utf-8")
        print(dict(blind_videos=len(entries), proposed_tracks=len(proposals)))
        return

    (args.out / "auto_tracks.json").write_text(json.dumps(all_acc, indent=2), encoding="utf-8")
    (args.out / "ambiguous_tracks.json").write_text(json.dumps(all_amb, indent=2), encoding="utf-8")
    (args.out / "ambiguous_tracks.html").write_text(render_tracks_html("Ambiguous Training Tracks", all_amb), encoding="utf-8")
    if mine_dir is not None:
        (mine_dir / "train.txt").write_text("\n".join(all_mined) + "\n", encoding="utf-8")
    summary = dict(
        videos=len(entries),
        accepted_tracks=len(all_acc),
        ambiguous_tracks=len(all_amb),
        by_view_label=dict(Counter((r["view"], r["label"], r["role"]) for r in all_acc)),
        positive_groups=sorted({r["group"] for r in all_acc if r["label"] == 1}),
        aerial_positive_groups=sorted({r["group"] for r in all_acc if r["label"] == 1 and r["view"] == "aerial"}),
        mined_frames=len(all_mined),
        reviewed_true_count=sum(1 for r in all_acc if r["reviewed"] is not False),
    )
    summary["by_view_label"] = {str(k): v for k, v in summary["by_view_label"].items()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
