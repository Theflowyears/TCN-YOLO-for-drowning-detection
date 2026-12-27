"""Multi-signal screening of candidate windows from the 40-video dual-domain cohort.

Uses:
  - Frozen yolo11s.pt (person verification on 3 frames per window: 0, 7, 15)
  - Local pinned ONNX CLIP (water context + distress-vs-normal margin on middle crop)
  - Kinematic cues from the precomputed 32-d motion tensor

Writes strictly under outputs/experiments/dual_v3/supervised_v4/:
  - screened_windows.jsonl
  - screening_summary.json
  - review/strips/<wid>.jpg
  - review/index.html (1-keystroke triage UI exporting decisions.json)

Does NOT fabricate Tier A labels, does NOT train models, and preserves >=20% GPU headroom.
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.tracking.geometry import iou

OUT = ROOT / "outputs/experiments/dual_v3/supervised_v4"
REVIEW = OUT / "review"
STRIPS = REVIEW / "strips"
TEACHER = ROOT / "outputs/experiments/dual_v3/annotation/teacher"
YOLO_WEIGHT = ROOT.parent / "drone-rescue-detection/weights/pretrained/yolo11s.pt"

MAX_WINDOWS_PER_VIDEO = 20

WATER_PROMPTS = [
    "a person struggling to stay above water and drowning",
    "a person in distress waving for help in water",
    "a rescuer helping a swimmer in water",
    "a person swimming normally in water",
    "a person floating or treading water calmly",
    "a swimmer seen from high aerial drone view over water",
]
NON_WATER_PROMPTS = [
    "a person sitting indoors or giving an interview",
    "a person standing on dry land or a boat deck",
    "a helicopter cabin or empty sky",
    "a pool wall lamp or static underwater fixture",
]
ALL_PROMPTS = WATER_PROMPTS + NON_WATER_PROMPTS
DISTRESS_IDXS = [0, 1, 2]
NORMAL_IDXS = [3, 4, 5]
WATER_IDXS = list(range(len(WATER_PROMPTS)))
NON_WATER_IDXS = list(range(len(WATER_PROMPTS), len(ALL_PROMPTS)))


def valid_box(b: list[float] | tuple[float, ...]) -> bool:
    x1, y1, x2, y2 = map(float, b)
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return False
    area = w * h
    if area < 0.0004 or area > 0.65:
        return False
    ar = max(w / h, h / w)
    return ar <= 5.5


def sample_windows(pt_path: Path, max_n: int = MAX_WINDOWS_PER_VIDEO) -> list[dict]:
    td = torch.load(pt_path, map_location="cpu", weights_only=False)
    raw = td.get("windows") or []
    good = []
    for wi, w in enumerate(raw):
        frames = w.get("frames") or []
        boxes = w.get("boxes") or []
        x = w.get("x")
        if len(frames) != 16 or len(boxes) != 16 or x is None or tuple(x.shape) != (16, 32):
            continue
        if not torch.isfinite(x).all():
            continue
        if not all(valid_box(b) for b in (boxes[0], boxes[7], boxes[15])):
            continue
        good.append((wi, w))
    if not good:
        return []
    # Deduplicate overlapping windows per track (min 8-frame gap in start frame)
    by_track: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for wi, w in good:
        by_track[int(w.get("track", 0))].append((wi, w))
    deduped = []
    for _, items in sorted(by_track.items()):
        items.sort(key=lambda it: int(it[1]["frames"][0]))
        last_start = -999
        for wi, w in items:
            s = int(w["frames"][0])
            if s - last_start >= 8:
                deduped.append((wi, w))
                last_start = s
    if len(deduped) > max_n:
        idxs = np.linspace(0, len(deduped) - 1, max_n, dtype=int)
        deduped = [deduped[i] for i in idxs]
    out = []
    for wi, w in deduped:
        x_np = w["x"].detach().cpu().numpy().astype(np.float32)
        speed_var = float(np.var(np.linalg.norm(x_np[:, 4:6], axis=-1)))
        out.append({
            "win_idx_in_pt": int(wi),
            "frames": [int(f) for f in w["frames"]],
            "boxes": [[float(v) for v in b] for b in w["boxes"]],
            "track": int(w.get("track", 0)),
            "view": str(w.get("view", "surface")),
            "speed_var": speed_var,
        })
    return out


def make_crop(frame: np.ndarray, box: list[float], scale: float = 1.8) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) * w / 2.0, (y1 + y2) * h / 2.0
    side = max(48.0, scale * max((x2 - x1) * w, (y2 - y1) * h))
    l = max(0, int(cx - side / 2.0))
    t = max(0, int(cy - side / 2.0))
    r = min(w, int(cx + side / 2.0))
    b = min(h, int(cy + side / 2.0))
    if r <= l or b <= t:
        return frame
    return frame[t:b, l:r]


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
    strip = np.hstack(tiles)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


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
        out_sims = []
        for i in range(0, len(bgr_crops), 16):
            batch = []
            for bgr in bgr_crops[i : i + 16]:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                im = ImageOps.fit(Image.fromarray(rgb), (224, 224), method=Image.Resampling.BICUBIC)
                arr_im = ((np.asarray(im, dtype=np.float32) / 255.0) - mean) / std
                batch.append(arr_im.transpose(2, 0, 1))
            vis_emb = norm(vis_sess.run(None, {"pixel_values": np.stack(batch)})[0])
            out_sims.append(vis_emb @ text_emb.T)
        return np.vstack(out_sims)

    return score_crops


def build_review_html(strip_items: list[dict]) -> None:
    REVIEW.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(strip_items, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>V3 Supervised Cohort Triage (1-Keystroke Tier A)</title>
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
    <button class="exp" onclick="exportJson()">Export decisions.json</button>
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
    `<span class="badge">${{idx+1}} / ${{ITEMS.length}}</span>` +
    `<span class="badge">${{it.bucket}}</span>` +
    `<span class="badge">${{it.view}}</span>` +
    `<span class="badge">decision: ${{d}}</span>`;
  document.getElementById('img').src = 'strips/' + it.window_id + '.jpg';
  document.getElementById('meta').innerHTML =
    `<b>${{it.window_id}}</b> | group: ${{it.canonical_group}} | frames: ${{it.frames[0]}}..${{it.frames[15]}}<br>` +
    `person_hits: ${{it.person_hits}}/3 | water-nonwater: ${{it.water_margin.toFixed(3)}} | distress_rank: ${{it.distress_rank_score.toFixed(3)}}<br>` +
    `title: ${{it.title}}`;
}}
function decide(v) {{ decisions[ITEMS[idx].window_id] = v; if (idx < ITEMS.length - 1) idx++; render(); }}
function step(d) {{ idx = Math.max(0, Math.min(ITEMS.length - 1, idx + d)); render(); }}
function exportJson() {{
  const blob = new Blob([JSON.stringify({{decisions}}, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'decisions.json'; a.click();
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


def main() -> None:
    from ultralytics import YOLO

    cohort = json.loads((OUT / "cohort.json").read_text(encoding="utf-8"))
    yolo = YOLO(str(YOLO_WEIGHT))
    score_crops = init_clip()

    STRIPS.mkdir(parents=True, exist_ok=True)
    all_screened: list[dict] = []
    stats = Counter()

    for vidx, v in enumerate(cohort["videos"]):
        pt_path = ROOT / v["pt_cache"]
        vid_path = Path(v["path"])
        if not pt_path.is_file() or not vid_path.is_file():
            stats["missing_video_or_pt"] += 1
            continue
        wins = sample_windows(pt_path, MAX_WINDOWS_PER_VIDEO)
        if not wins:
            stats["no_valid_windows"] += 1
            continue

        # Gather all unique frame indices needed for this video (0, 5, 7, 10, 15)
        needed: set[int] = set()
        for w in wins:
            for pos in (0, 5, 7, 10, 15):
                needed.add(w["frames"][pos])

        cap = cv2.VideoCapture(str(vid_path))
        decoded: dict[int, np.ndarray] = {}
        try:
            last = -1
            for fi in sorted(needed):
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

        # Run YOLO person verification on positions 0, 7, 15 per window
        yolo_imgs = []
        yolo_meta = []
        for wi, w in enumerate(wins):
            for pos in (0, 7, 15):
                fi = w["frames"][pos]
                if fi in decoded:
                    yolo_imgs.append(decoded[fi])
                    yolo_meta.append((wi, w["boxes"][pos]))
        hits_by_win = Counter()
        for i in range(0, len(yolo_imgs), 16):
            batch_im = yolo_imgs[i : i + 16]
            preds = yolo.predict(batch_im, imgsz=640, device="cuda:0", conf=0.18, classes=[0], verbose=False)
            for (wi, tbox), pred in zip(yolo_meta[i : i + 16], preds, strict=True):
                if pred.boxes is not None and len(pred.boxes) > 0:
                    if any(iou(tbox, b) >= 0.20 for b in pred.boxes.xyxyn.tolist()):
                        hits_by_win[wi] += 1

        # Run ONNX CLIP on middle frame crop (pos 7)
        mid_crops = []
        mid_idxs = []
        for wi, w in enumerate(wins):
            fi = w["frames"][7]
            if fi in decoded:
                mid_crops.append(make_crop(decoded[fi], w["boxes"][7], scale=1.8))
                mid_idxs.append(wi)
        sims = score_crops(mid_crops)
        sims_by_win = {wi: sims[j] for j, wi in enumerate(mid_idxs)}

        for wi, w in enumerate(wins):
            wid = f"{v['stem']}_t{w['track']}_f{w['frames'][0]}"
            phits = int(hits_by_win[wi])
            s = sims_by_win.get(wi)
            if s is None:
                stats["missing_mid_frame"] += 1
                continue
            water_sc = float(np.max(s[WATER_IDXS]))
            non_water_sc = float(np.max(s[NON_WATER_IDXS]))
            water_margin = water_sc - non_water_sc
            distress_sc = float(np.max(s[DISTRESS_IDXS]))
            normal_sc = float(np.max(s[NORMAL_IDXS]))
            distress_rank = (distress_sc - normal_sc) + 0.05 * min(w["speed_var"], 2.0)

            person_ok = phits >= 2
            water_ok = water_margin >= -0.01
            passed = person_ok and water_ok

            if not passed:
                stats["rejected_person_or_water"] += 1
                tier = "rejected"
                prov_label = None
                pending = False
            elif v["bucket"] in ("normal_swimming_negative", "aerial_uav_negative"):
                tier = "B"
                prov_label = 0
                pending = False
                stats["tier_b_normal_neg"] += 1
            else:
                tier = "B_candidate"
                prov_label = 1
                pending = True
                stats["tier_b_rescue_candidate"] += 1

            rec = {
                "window_id": wid,
                "stem": v["stem"],
                "sha256": v["sha256"],
                "video_path": v["path"],
                "pt_cache": v["pt_cache"],
                "win_idx_in_pt": w["win_idx_in_pt"],
                "canonical_group": v["canonical_group"],
                "bucket": v["bucket"],
                "title": v["title"],
                "view": "aerial" if v["domain_hint"] == "aerial" else w["view"],
                "track": w["track"],
                "frames": w["frames"],
                "boxes": w["boxes"],
                "person_hits": phits,
                "water_margin": round(water_margin, 5),
                "distress_rank_score": round(distress_rank, 5),
                "passed_checks": passed,
                "tier": tier,
                "provisional_label": prov_label,
                "pending_visual_confirm": pending,
                "blind": False,
            }
            all_screened.append(rec)

        print(f"[{vidx+1}/{len(cohort['videos'])}] {v['stem']} ({v['bucket']}): wins={len(wins)} cum_pass={stats['tier_b_normal_neg']+stats['tier_b_rescue_candidate']}", flush=True)

    # Render contact strips for top ~180 rescue candidates + ~40 sampled negatives
    rescue_pass = sorted(
        [r for r in all_screened if r["tier"] == "B_candidate"],
        key=lambda r: -r["distress_rank_score"],
    )[:180]
    neg_pass = [r for r in all_screened if r["tier"] == "B"]
    if len(neg_pass) > 40:
        idxs = np.linspace(0, len(neg_pass) - 1, 40, dtype=int)
        neg_sample = [neg_pass[i] for i in idxs]
    else:
        neg_sample = neg_pass

    to_strip = rescue_pass + neg_sample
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
            "bucket": r["bucket"],
            "view": r["view"],
            "canonical_group": r["canonical_group"],
            "frames": r["frames"],
            "person_hits": r["person_hits"],
            "water_margin": r["water_margin"],
            "distress_rank_score": r["distress_rank_score"],
            "title": r["title"],
        }
        for r in to_strip
    ])

    screened_path = OUT / "screened_windows.jsonl"
    screened_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in all_screened),
        encoding="utf-8",
        newline="\n",
    )

    passed_rows = [r for r in all_screened if r["passed_checks"]]
    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_windows_evaluated": len(all_screened),
        "total_passed": len(passed_rows),
        "strips_rendered": len(to_strip),
        "stats": dict(stats),
        "passed_by_view_and_tier": dict(Counter(f"{r['view']}:{r['tier']}" for r in passed_rows)),
        "passed_unique_groups": len({r["canonical_group"] for r in passed_rows}),
        "review_html": str((REVIEW / "index.html").relative_to(ROOT).as_posix()),
    }
    (OUT / "screening_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
