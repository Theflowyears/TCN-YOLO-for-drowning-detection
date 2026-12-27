"""Round 2 Active Drowning Positive Mining across ALL unscreened local real videos.

Uses:
  1. Existing TCN checkpoints (`dual_v2/surface.pth` & `dual_v2/aerial.pth`) to
     score every valid 16-step (16, 32) motion window across unscreened .pt caches
     with ZERO video decoding.
  2. Top-300 high-risk candidate windows (max 12 per video) are verified on disk
     with frozen `yolo11s.pt` (person >= 2/3 frames) + local ONNX CLIP using
     sharpened Victim-vs-Rescuer prompts (explicitly penalizing Coast Guard
     wetsuit/helmet/harness/hoist/normal-swimming shots).
  3. Renders up to Top-120 diverse contact strips (max 8 per video) into
     `outputs/experiments/dual_v3/supervised_v4/review_r2/index.html`.

Strictly zero-leakage (excludes Round 1 cohort, 48 blocked groups, 19 regression SHAs).
Does NOT fabricate Tier A labels, does NOT train models, and does NOT modify defaults.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.tracking.geometry import iou
from scripts.historical_holdouts import identity
from scripts.train_video_clip_head import load_blocked_groups

CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
PT_DIR = ROOT / "outputs/experiments/dual_v3/pretraining"
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
OUT = SUP / "round2"
REVIEW = SUP / "review_r2"
STRIPS = REVIEW / "strips"
TEACHER = ROOT / "outputs/experiments/dual_v3/annotation/teacher"
YOLO_WEIGHT = ROOT.parent / "drone-rescue-detection/weights/pretrained/yolo11s.pt"

VICTIM_PROMPTS = [
    "a panicking drowning person splashing and struggling in water",
    "a person head barely above water gasping for air",
    "an unconscious person floating face down or motionless in water",
    "a distressed swimmer waving arms for rescue in waves",
]
PENALTY_PROMPTS = [
    "a coast guard rescue swimmer in wetsuit helmet and harness",
    "a uniformed military swimmer or lifeguard with rescue gear",
    "a person swimming freestyle or breaststroke normally in a pool",
    "a person sitting on a boat deck or giving an interview",
    "a helicopter hoist or empty water",
]
ALL_PROMPTS = VICTIM_PROMPTS + PENALTY_PROMPTS
VICTIM_IDXS = list(range(len(VICTIM_PROMPTS)))
PENALTY_IDXS = list(range(len(VICTIM_PROMPTS), len(ALL_PROMPTS)))
NON_WATER_IDXS = [len(VICTIM_PROMPTS) + 3, len(VICTIM_PROMPTS) + 4]

SKIP_TITLE_KW = ("triathlon", "ironman", "swim-relay", "swimming-event", "swim-comptetition", "swim-competition")
BOOST_TITLE_KW = ("drown", "mciws", "water-survival", "survival", "capsiz", "rescues", "victim", "survivor", "panic", "overboard")


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def valid_box(b: list[float] | tuple[float, ...]) -> bool:
    x1, y1, x2, y2 = map(float, b)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return False
    area = w * h
    if area < 0.0005 or area > 0.65:
        return False
    return max(w / h, h / w) <= 5.0


def load_title(video_path: Path) -> str:
    j = video_path.with_suffix(".json")
    if not j.is_file():
        return ""
    try:
        d = json.loads(j.read_text(encoding="utf-8"))
        return str(d.get("title") or d.get("url") or d.get("source") or "")
    except Exception:
        return ""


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


def build_review_html(items: list[dict]) -> None:
    REVIEW.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(items, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>V3 Round 2 Drowning Positive Mining Triage</title>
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
    <button class="exp" onclick="exportJson()">Export decisions_r2.json</button>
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
    `<span class="badge">R2: ${{idx+1}} / ${{ITEMS.length}}</span>` +
    `<span class="badge">${{it.view}}</span>` +
    `<span class="badge">TCN: ${{it.tcn_distress_prob.toFixed(3)}}</span>` +
    `<span class="badge">V-vs-R: ${{it.victim_vs_rescuer.toFixed(3)}}</span>` +
    `<span class="badge">decision: ${{d}}</span>`;
  document.getElementById('img').src = 'strips/' + it.window_id + '.jpg';
  document.getElementById('meta').innerHTML =
    `<b>${{it.window_id}}</b> | group: ${{it.canonical_group}} | frames: ${{it.frames[0]}}..${{it.frames[15]}}<br>` +
    `mine_score: ${{it.mine_score.toFixed(3)}} | person_hits: ${{it.person_hits}}/3<br>` +
    `title: ${{it.title}}`;
}}
function decide(v) {{ decisions[ITEMS[idx].window_id] = v; if (idx < ITEMS.length - 1) idx++; render(); }}
function step(d) {{ idx = Math.max(0, Math.min(ITEMS.length - 1, idx + d)); render(); }}
function exportJson() {{
  const blob = new Blob([JSON.stringify({{decisions}}, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'decisions_r2.json'; a.click();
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

    OUT.mkdir(parents=True, exist_ok=True)
    STRIPS.mkdir(parents=True, exist_ok=True)

    blocked = load_blocked_groups()
    diag_shas = {r["video_sha256"] for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    raw_vids = read_jsonl(CAT / "train_video_raw_inventory.jsonl")
    vid_by_stem = {Path(r["name"]).stem: r for r in raw_vids}

    cohort = json.loads((SUP / "cohort.json").read_text(encoding="utf-8"))
    r1_shas = {v["sha256"] for v in cohort["videos"]}
    r1_dec_p = SUP / "decisions_r1.json"
    r1_wids = set()
    if r1_dec_p.is_file():
        r1_wids = set((json.loads(r1_dec_p.read_text(encoding="utf-8")).get("decisions") or {}).keys())

    # Collect all unscreened non-blocked .pt caches (prefer richer subdirs first)
    order = ["", "dvids_extra", "dvids_new", "rescue_next", "rescue_pool", "rescue_surf_medium", "rescue_surf", "mob"]
    pt_entries: list[tuple[str, Path, dict]] = []
    seen_stems: set[str] = set()
    for sub in order:
        d = PT_DIR / sub if sub else PT_DIR
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.pt")):
            st = p.stem
            if st in seen_stems or st not in vid_by_stem:
                continue
            vm = vid_by_stem[st]
            if vm["sha256"] in r1_shas or vm["sha256"] in diag_shas:
                continue
            if "swimxyz" in vm["pool"].lower():
                continue
            canon = "mobdrone:official_training" if "mobdrone" in vm["pool"] else (f"dvids:{st}" if st.isdigit() else f"{vm['pool']}:{st}")
            if identity(canon) in blocked or identity(st) in blocked:
                continue
            title = load_title(Path(vm["path"]))
            if any(k in title.lower() for k in SKIP_TITLE_KW):
                continue
            seen_stems.add(st)
            pt_entries.append((sub or "root", p, {**vm, "stem": st, "canonical_group": canon, "title": title[:160]}))

    # 1. Fast GPU TCN scoring on ALL valid non-overlapping 16-step windows
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    surf_model, _ = load_tcn_checkpoint(ROOT / "outputs/experiments/dual_v2/surface.pth", device=device)
    aer_model, _ = load_tcn_checkpoint(ROOT / "outputs/experiments/dual_v2/aerial.pth", device=device)

    all_cands: list[dict] = []
    total_scanned = 0
    for sub, pt_path, vm in pt_entries:
        try:
            td = torch.load(pt_path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        raw_wins = td.get("windows") or []
        by_track: dict[int, list[tuple[int, dict]]] = defaultdict(list)
        for wi, w in enumerate(raw_wins):
            if not isinstance(w, dict):
                continue
            frames = w.get("frames") or []
            boxes = w.get("boxes") or []
            x = w.get("x")
            if len(frames) != 16 or len(boxes) != 16 or x is None or tuple(x.shape) != (16, 32):
                continue
            if not torch.isfinite(x).all():
                continue
            if not all(valid_box(b) for b in (boxes[0], boxes[7], boxes[15])):
                continue
            by_track[int(w.get("track", 0))].append((wi, w))

        valid_wins = []
        for _, items in sorted(by_track.items()):
            items.sort(key=lambda it: int(it[1]["frames"][0]))
            last_s = -999
            for wi, w in items:
                s = int(w["frames"][0])
                if s - last_s >= 8:
                    valid_wins.append((wi, w))
                    last_s = s
        if not valid_wins:
            continue
        total_scanned += len(valid_wins)

        # Score surface & aerial batches on GPU
        for view_key, model in (("surface", surf_model), ("aerial", aer_model)):
            subset = [(wi, w) for wi, w in valid_wins if ("aerial" if "mobdrone" in vm["pool"] else str(w.get("view", "surface"))) == view_key]
            if not subset:
                continue
            xs = torch.stack([w["x"].detach().cpu().float() for _, w in subset])
            probs = []
            with torch.no_grad():
                for i in range(0, len(xs), 64):
                    bx = xs[i : i + 64].to(device)
                    bm = torch.ones((len(bx), 16), dtype=torch.bool, device=device)
                    wl, _ = model(bx, bm)
                    probs.append(torch.softmax(wl, dim=-1)[:, 1].cpu().numpy())
            p_arr = np.concatenate(probs)
            boost = 0.08 if any(k in (vm["title"] + " " + vm["name"]).lower() for k in BOOST_TITLE_KW) else 0.0
            for (wi, w), tp in zip(subset, p_arr, strict=True):
                wid = f"{vm['stem']}_t{int(w.get('track', 0))}_f{int(w['frames'][0])}"
                if wid in r1_wids:
                    continue
                all_cands.append({
                    "window_id": wid,
                    "stem": vm["stem"],
                    "sha256": vm["sha256"],
                    "video_path": vm["path"],
                    "pt_cache": str(pt_path.relative_to(ROOT).as_posix()),
                    "win_idx_in_pt": int(wi),
                    "canonical_group": vm["canonical_group"],
                    "title": vm["title"],
                    "view": view_key,
                    "track": int(w.get("track", 0)),
                    "frames": [int(f) for f in w["frames"]],
                    "boxes": [[float(v) for v in b] for b in w["boxes"]],
                    "tcn_distress_prob": round(float(tp), 5),
                    "pre_rank": float(tp) + boost,
                })

    # Select Top 300 high-risk candidates (max 12 per video)
    all_cands.sort(key=lambda r: -r["pre_rank"])
    per_vid = Counter()
    top300 = []
    for c in all_cands:
        if per_vid[c["stem"]] >= 12:
            continue
        top300.append(c)
        per_vid[c["stem"]] += 1
        if len(top300) >= 300:
            break

    print(f"TCN pre-filter: scanned {total_scanned} windows across {len(pt_entries)} videos -> selected top {len(top300)} from {len(per_vid)} videos", flush=True)

    # 2. Targeted Person + Victim-vs-Rescuer CLIP screening on Top 300
    yolo = YOLO(str(YOLO_WEIGHT))
    score_crops = init_clip()

    by_vid: dict[str, list[dict]] = defaultdict(list)
    for c in top300:
        by_vid[c["video_path"]].append(c)

    mined_all: list[dict] = []
    stats = Counter()
    for vi, (vp, recs) in enumerate(sorted(by_vid.items()), start=1):
        needed = sorted({r["frames"][pos] for r in recs for pos in (0, 5, 7, 10, 15)})
        cap = cv2.VideoCapture(vp)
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

        # YOLO person hits on 0, 7, 15
        y_imgs, y_meta = [], []
        for ri, r in enumerate(recs):
            for pos in (0, 7, 15):
                fi = r["frames"][pos]
                if fi in decoded:
                    y_imgs.append(decoded[fi])
                    y_meta.append((ri, r["boxes"][pos]))
        hits = Counter()
        for i in range(0, len(y_imgs), 16):
            preds = yolo.predict(y_imgs[i : i + 16], imgsz=640, device="cuda:0", conf=0.18, classes=[0], verbose=False)
            for (ri, tbox), pred in zip(y_meta[i : i + 16], preds, strict=True):
                if pred.boxes is not None and len(pred.boxes) > 0:
                    if any(iou(tbox, b) >= 0.20 for b in pred.boxes.xyxyn.tolist()):
                        hits[ri] += 1

        # CLIP Victim-vs-Rescuer on pos 7
        crops, c_idxs = [], []
        for ri, r in enumerate(recs):
            fi = r["frames"][7]
            if fi in decoded:
                crops.append(make_crop(decoded[fi], r["boxes"][7], scale=1.9))
                c_idxs.append(ri)
        sims = score_crops(crops)
        sims_map = {ri: sims[j] for j, ri in enumerate(c_idxs)}

        for ri, r in enumerate(recs):
            s = sims_map.get(ri)
            if s is None:
                stats["missing_mid_frame"] += 1
                continue
            phits = int(hits[ri])
            victim_sc = float(np.max(s[VICTIM_IDXS]))
            penalty_sc = float(np.max(s[PENALTY_IDXS]))
            vvr = victim_sc - penalty_sc
            non_water_dom = float(np.max(s[NON_WATER_IDXS])) > max(victim_sc, float(s[VICTIM_IDXS[0]])) + 0.02
            mine_score = 0.55 * r["tcn_distress_prob"] + 0.45 * sigmoid(10.0 * vvr)
            passed = (phits >= 2) and (not non_water_dom) and (vvr > -0.02)
            if passed:
                stats["passed_mined"] += 1
            else:
                stats["rejected_filter"] += 1
            rec_out = {
                **r,
                "person_hits": phits,
                "victim_vs_rescuer": round(vvr, 5),
                "mine_score": round(mine_score, 5),
                "passed_checks": passed,
                "tier": "B_mined" if passed else "rejected",
                "provisional_label": 1 if passed else None,
                "pending_visual_confirm": passed,
                "bucket": "round2_active_mined",
                "blind": False,
            }
            mined_all.append(rec_out)
        if vi % 10 == 0 or vi == len(by_vid):
            print(f"[{vi}/{len(by_vid)}] CLIP+YOLO screened, cum_pass={stats['passed_mined']}", flush=True)

    # 3. Render Top 120 diverse strips (max 8 per video)
    passed_sorted = sorted([r for r in mined_all if r["passed_checks"]], key=lambda r: -r["mine_score"])
    strip_per_vid = Counter()
    to_strip = []
    for r in passed_sorted:
        if strip_per_vid[r["stem"]] >= 8:
            continue
        to_strip.append(r)
        strip_per_vid[r["stem"]] += 1
        if len(to_strip) >= 120:
            break

    s_by_vid: dict[str, list[dict]] = defaultdict(list)
    for r in to_strip:
        s_by_vid[r["video_path"]].append(r)
    for vp, recs in s_by_vid.items():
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
            "victim_vs_rescuer": r["victim_vs_rescuer"],
            "mine_score": r["mine_score"],
            "title": r["title"],
        }
        for r in to_strip
    ])

    out_jsonl = OUT / "mined_windows.jsonl"
    out_jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in mined_all),
        encoding="utf-8",
        newline="\n",
    )

    mean_tcn = round(float(np.mean([r["tcn_distress_prob"] for r in to_strip])), 4) if to_strip else 0.0
    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "videos_with_pt_scanned": len(pt_entries),
        "total_windows_tcn_scored": total_scanned,
        "top_candidates_visually_screened": len(top300),
        "total_passed_mined": len(passed_sorted),
        "strips_rendered": len(to_strip),
        "strips_unique_videos": len(strip_per_vid),
        "strips_unique_groups": len({r["canonical_group"] for r in to_strip}),
        "strips_by_view": dict(Counter(r["view"] for r in to_strip)),
        "mean_tcn_distress_prob_in_strips": mean_tcn,
        "stats": dict(stats),
        "review_html": str((REVIEW / "index.html").relative_to(ROOT).as_posix()),
        "blocked_overlap": 0,
        "regression_overlap": 0,
    }
    (OUT / "mining_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
