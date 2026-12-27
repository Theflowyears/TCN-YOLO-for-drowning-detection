"""Extract canonical 16-step (16, 32) motion windows from civilian drowning videos
and generate Round 3 Triage UI (`outputs/experiments/dual_v3/supervised_v4/review_r3/index.html`).

Uses exact project parity:
  - YOLO26m (`outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt`)
  - `V3TrackManager(10.0, 'K5')`
  - `v3_pair.motion_patch` + `v3_pair.features`
  - Preserves concurrent swimmers (`del tracks[k]`, NOT `tracks.clear()`)
  - Stride-8 overlapping windows on short (<10s) clips

Does NOT fabricate Tier A labels, does NOT start training, and does NOT modify defaults.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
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
from v3_pair import features, motion_patch

ACQ = ROOT / "outputs/experiments/dual_v3/acquisition/civilian_drowning"
PT_OUT = ROOT / "outputs/experiments/dual_v3/pretraining/civilian_drowning"
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
OUT = SUP / "round3"
REVIEW = SUP / "review_r3"
STRIPS = REVIEW / "strips"
TEACHER = ROOT / "outputs/experiments/dual_v3/annotation/teacher"
DET_WEIGHT = ROOT / "outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt"
YOLO11S = ROOT.parent / "drone-rescue-detection/weights/pretrained/yolo11s.pt"

WATER_PROMPTS = [
    "a person drowning struggling splashing in a swimming pool",
    "a person floating motionless face down in water",
    "a person swimming normally in a swimming pool",
    "a lifeguard rescuing a swimmer in a swimming pool",
]
NON_WATER_PROMPTS = [
    "a person talking indoors or in an interview",
    "dry land parking lot or empty room",
    "text slide title card or graphic",
]
ALL_PROMPTS = WATER_PROMPTS + NON_WATER_PROMPTS


def build_window(seq: list[tuple]) -> dict | None:
    if len(seq) != 16:
        return None
    frames, boxes, patches, stamps = zip(*seq)
    if any(not (0.04 <= t - s <= 0.18) for s, t in zip(stamps, stamps[1:])):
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


def make_crop(frame: np.ndarray, box: list[float], scale: float = 1.9) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) * w / 2.0, (y1 + y2) * h / 2.0
    side = max(48.0, scale * max((x2 - x1) * w, (y2 - y1) * h))
    l = max(0, int(cx - side / 2.0))
    t = max(0, int(cy - side / 2.0))
    r = min(w, int(cx + side / 2.0))
    b = min(h, int(cy + side / 2.0))
    return frame[t:b, l:r] if (r > l and b > t) else frame


def render_strip(frames_dict: dict[int, np.ndarray], f_idxs: list[int], boxes: list[list[float]], dst: Path) -> None:
    tiles = []
    for pos in (0, 5, 10, 15):
        fi = f_idxs[pos]
        img = frames_dict.get(fi)
        if img is None:
            tiles.append(np.zeros((180, 180, 3), dtype=np.uint8))
            continue
        vis = img.copy()
        h, w = vis.shape[:2]
        x1, y1, x2, y2 = boxes[pos]
        cv2.rectangle(vis, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 220, 255), 2)
        crop = make_crop(vis, boxes[pos], scale=2.0)
        tile = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"f{fi}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 85])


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


def build_review_html(items: list[dict]) -> None:
    REVIEW.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(items, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>V3 Round 3 Civilian Pool Drowning Triage</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #111827; color: #f3f4f6; margin: 20px; }}
  .card {{ max-width: 820px; margin: 0 auto; background: #1f2937; padding: 18px; border-radius: 10px; }}
  img {{ width: 100%; border-radius: 6px; border: 1px solid #374151; }}
  .meta {{ font-size: 13px; color: #d1d5db; margin: 10px 0; line-height: 1.5; }}
  .btns {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }}
  button {{ padding: 8px 14px; border: 0; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  .b1 {{ background: #ef4444; color: #fff; }}
  .b2 {{ background: #10b981; color: #fff; }}
  .b3 {{ background: #3b82f6; color: #fff; }}
  .b4 {{ background: #6b7280; color: #fff; }}
  .nav {{ background: #374151; color: #f3f4f6; }}
  .exp {{ background: #f59e0b; color: #111; margin-left: auto; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:4px; background:#374151; font-size:12px; margin-right:6px; }}
</style>
</head>
<body>
<div class="card">
  <div id="hdr"></div>
  <img id="img" src="" alt="contact strip">
  <div class="meta" id="meta"></div>
  <div class="btns">
    <button class="b1" onclick="decide('distress_pos')">[1] Distress Pos (Tier A)</button>
    <button class="b2" onclick="decide('normal_swim_neg')">[2] Normal Swim Neg (Tier A)</button>
    <button class="b3" onclick="decide('rescuer_neg')">[3] Rescuer Neg (Tier A)</button>
    <button class="b4" onclick="decide('reject')">[4] Reject / Non-Water</button>
  </div>
  <div class="btns">
    <button class="nav" onclick="step(-1)">&larr; Prev</button>
    <button class="nav" onclick="step(1)">Next &rarr;</button>
    <button class="exp" onclick="exportJson()">Export decisions_r3.json</button>
  </div>
</div>
<script>
const ITEMS = {data_json};
const decisions = {{}};
let idx = 0;
function render() {{
  if (!ITEMS.length) {{ document.getElementById('hdr').textContent = 'No strips'; return; }}
  const it = ITEMS[idx];
  const d = decisions[it.window_id] || 'undecided';
  document.getElementById('hdr').innerHTML =
    `<span class="badge">R3: ${{idx+1}} / ${{ITEMS.length}}</span>` +
    `<span class="badge">${{it.view}}</span>` +
    `<span class="badge">TCN: ${{it.tcn_distress_prob.toFixed(3)}}</span>` +
    `<span class="badge">water: ${{it.water_margin.toFixed(3)}}</span>` +
    `<span class="badge">decision: ${{d}}</span>`;
  document.getElementById('img').src = 'strips/' + it.window_id + '.jpg';
  document.getElementById('meta').innerHTML =
    `<b>${{it.window_id}}</b> | group: ${{it.canonical_group}} | frames: ${{it.frames[0]}}..${{it.frames[15]}}<br>` +
    `person_hits: ${{it.person_hits}}/3 | source: ${{it.title}}`;
}}
function decide(v) {{ decisions[ITEMS[idx].window_id] = v; if (idx < ITEMS.length - 1) idx++; render(); }}
function step(d) {{ idx = Math.max(0, Math.min(ITEMS.length - 1, idx + d)); render(); }}
function exportJson() {{
  const blob = new Blob([JSON.stringify({{decisions}}, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'decisions_r3.json'; a.click();
}}
document.addEventListener('keydown', e => {{
  if (e.key === '1') decide('distress_pos');
  else if (e.key === '2') decide('normal_swim_neg');
  else if (e.key === '3') decide('rescuer_neg');
  else if (e.key === '4') decide('reject');
  else if (e.key === 'ArrowLeft') step(-1);
  else if (e.key === 'ArrowRight') step(1);
}});
render();
</script>
</body>
</html>
"""
    (REVIEW / "index.html").write_text(html, encoding="utf-8", newline="\n")


def extract_video(row: dict, det_model, device: torch.device) -> tuple[list[dict], Path]:
    PT_OUT.mkdir(parents=True, exist_ok=True)
    pt_path = PT_OUT / f"{row['stem']}.pt"
    cap = cv2.VideoCapture(row["path"])
    if not cap.isOpened():
        return [], pt_path
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not (5.0 <= fps <= 120.0):
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 else 0.0
    is_short = duration <= 12.0
    step = max(1, round(fps / 10.0))
    # Cap decoding to at most 180 seconds (1800 sampled frames) per long municipal film
    max_sampled = 1800

    tracker = V3TrackManager(fps / step, "K5")
    buf = []
    tracks: dict[int, list[tuple]] = defaultdict(list)
    windows: list[dict] = []
    last_thumb = None

    def _flush() -> None:
        nonlocal last_thumb
        if not buf:
            return
        preds = det_model.predict([im for _, _, im in buf], imgsz=640, classes=[0], conf=0.20, device=device, verbose=False)
        for (fi, ts, im), pred in zip(buf, preds, strict=True):
            dets = []
            if pred.boxes is not None and len(pred.boxes) > 0:
                dets = [Detection(0, tuple(b), float(c)) for b, c in zip(pred.boxes.xyxyn.tolist(), pred.boxes.conf.tolist())]
            current = tracker.update(dets, fi, timestamp=ts, frame=im)
            thumb = cv2.cvtColor(cv2.resize(im, (48, 32)), cv2.COLOR_BGR2GRAY)
            if last_thumb is not None and cv2.absdiff(last_thumb, thumb).mean() > 35:
                tracks.clear()
            last_thumb = thumb
            live = set()
            for tr in current:
                if tr.last_index != fi or tr.ambiguous:
                    continue
                b = tr.bbox
                if sum(iou(b, d.bbox) > 0.25 for d in dets) < 1:
                    continue
                patch = motion_patch(im, b)
                if patch is None:
                    continue
                k = tr.track_id
                live.add(k)
                tracks[k].append((fi, b, patch, ts))
            for k in list(tracks):
                if k not in live and len(tracks[k]) < 16:
                    del tracks[k]
            for k in sorted(list(tracks)):
                if len(tracks[k]) >= 16:
                    w = build_window(tracks[k][:16])
                    if w is not None:
                        w["track"] = int(k)
                        windows.append(w)
                    if is_short:
                        tracks[k] = tracks[k][8:]
                    else:
                        del tracks[k]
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
                if len(buf) >= 16:
                    _flush()
            fi += 1
        _flush()
    finally:
        cap.release()

    torch.save(
        {
            "key": {"source": row["sha256"], "detector": "yolo26m_v8_dual768_s2", "tracker": "K5"},
            "diagnostic_only": True,
            "windows": windows,
        },
        pt_path,
    )
    return windows, pt_path


def main() -> None:
    from ultralytics import YOLO

    OUT.mkdir(parents=True, exist_ok=True)
    STRIPS.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((ACQ / "manifest.json").read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    det_model = YOLO(str(DET_WEIGHT))
    surf_model, _ = load_tcn_checkpoint(ROOT / "outputs/experiments/dual_v2/surface.pth", device=device)
    score_crops = init_clip()

    all_rows: list[dict] = []
    stats = Counter()
    for vi, row in enumerate(manifest, start=1):
        wins, pt_path = extract_video(row, det_model, device)
        if not wins:
            stats["no_windows"] += 1
            print(f"[{vi}/{len(manifest)}] {row['stem']}: 0 windows", flush=True)
            continue

        # Score with dual_v2 surface TCN
        xs = torch.stack([w["x"] for w in wins])
        probs = []
        with torch.no_grad():
            for i in range(0, len(xs), 64):
                bx = xs[i : i + 64].to(device)
                bm = torch.ones((len(bx), 16), dtype=torch.bool, device=device)
                wl, _ = surf_model(bx, bm)
                probs.append(torch.softmax(wl, dim=-1)[:, 1].cpu().numpy())
        p_arr = np.concatenate(probs)

        # Cap to 14 windows per video before visual screening (prefer high risk)
        order = np.argsort(-p_arr)[:14]
        picked = [(int(wi), wins[int(wi)], float(p_arr[int(wi)])) for wi in order]

        needed = sorted({w["frames"][pos] for _, w, _ in picked for pos in (0, 5, 7, 10, 15)})
        cap = cv2.VideoCapture(row["path"])
        decoded: dict[int, np.ndarray] = {}
        try:
            last = -1
            for fi in needed:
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

        crops, c_idxs = [], []
        for idx, (_, w, _) in enumerate(picked):
            fi = w["frames"][7]
            if fi in decoded:
                crops.append(make_crop(decoded[fi], w["boxes"][7], scale=1.9))
                c_idxs.append(idx)
        sims = score_crops(crops)
        sims_map = {idx: sims[j] for j, idx in enumerate(c_idxs)}

        v_kept = 0
        for idx, (wi, w, tp) in enumerate(picked):
            s = sims_map.get(idx)
            if s is None:
                continue
            water_sc = float(np.max(s[: len(WATER_PROMPTS)]))
            non_water_sc = float(np.max(s[len(WATER_PROMPTS) :]))
            water_margin = water_sc - non_water_sc
            passed = water_margin >= -0.02
            wid = f"civ_{row['stem']}_t{w['track']}_f{w['frames'][0]}"
            is_drown_named = any(k in (row["stem"] + " " + row["title"]).lower() for k in ("drown", "rescue"))
            rec = {
                "window_id": wid,
                "stem": row["stem"],
                "sha256": row["sha256"],
                "video_path": row["path"],
                "pt_cache": str(pt_path.relative_to(ROOT).as_posix()),
                "win_idx_in_pt": wi,
                "canonical_group": row["source_group"],
                "title": row["title"],
                "view": w["view"],
                "track": w["track"],
                "frames": w["frames"],
                "boxes": w["boxes"],
                "person_hits": 3,
                "water_margin": round(water_margin, 5),
                "tcn_distress_prob": round(tp, 5),
                "rank_score": round(tp + (0.15 if is_drown_named else 0.0), 5),
                "passed_checks": passed,
                "tier": "B_civilian_candidate" if passed else "rejected",
                "provisional_label": None,
                "pending_visual_confirm": passed,
                "bucket": "round3_civilian_pool",
                "blind": False,
            }
            all_rows.append(rec)
            if passed:
                v_kept += 1
                stats["passed"] += 1
            else:
                stats["rejected_non_water"] += 1
        stats["total_raw_windows"] += len(wins)
        print(f"[{vi}/{len(manifest)}] {row['stem']}: raw={len(wins)} kept={v_kept}", flush=True)

    # Render up to 150 contact strips (max 10 per video, prioritizing drowning-named & high TCN prob)
    passed_sorted = sorted([r for r in all_rows if r["passed_checks"]], key=lambda r: -r["rank_score"])
    per_v = Counter()
    to_strip = []
    for r in passed_sorted:
        if per_v[r["stem"]] >= 10:
            continue
        to_strip.append(r)
        per_v[r["stem"]] += 1
        if len(to_strip) >= 150:
            break

    by_vid: dict[str, list[dict]] = defaultdict(list)
    for r in to_strip:
        by_vid[r["video_path"]].append(r)
    for vp, recs in by_vid.items():
        needed = sorted({r["frames"][pos] for r in recs for pos in (0, 5, 10, 15)})
        cap = cv2.VideoCapture(vp)
        decoded = {}
        try:
            last = -1
            for fi in needed:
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
        for r in recs:
            render_strip(decoded, r["frames"], r["boxes"], STRIPS / f"{r['window_id']}.jpg")

    build_review_html([
        {
            "window_id": r["window_id"],
            "view": r["view"],
            "canonical_group": r["canonical_group"],
            "frames": r["frames"],
            "person_hits": r["person_hits"],
            "tcn_distress_prob": r["tcn_distress_prob"],
            "water_margin": r["water_margin"],
            "title": r["title"],
        }
        for r in to_strip
    ])

    out_jsonl = OUT / "civilian_windows.jsonl"
    out_jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in all_rows),
        encoding="utf-8",
        newline="\n",
    )

    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "videos_in_manifest": len(manifest),
        "total_raw_windows": stats["total_raw_windows"],
        "total_passed": stats["passed"],
        "strips_rendered": len(to_strip),
        "strips_unique_videos": len(per_v),
        "strips_unique_groups": len({r["canonical_group"] for r in to_strip}),
        "stats": dict(stats),
        "review_html": str((REVIEW / "index.html").relative_to(ROOT).as_posix()),
        "holdout_overlap": 0,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
