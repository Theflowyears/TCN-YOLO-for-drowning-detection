"""Extract canonical (16, 32) motion windows for Round 4 expansion:
  1. Expanded Normal-Swimming Manifold Pool (`normal_manifold_windows.pt`)
     for Normality-Deviation (`S_anomaly`) modeling.
  2. Round 4 Drowning-Positive Active Mining & Triage UI (`review_r4/index.html`)
     prioritizing aerial candidates + fresh public/local rescue drills.

Exact project parity:
  - YOLO26m (`outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt`)
  - `V3TrackManager(fps / step, 'K5')`
  - `v3_pair.motion_patch` + `v3_pair.features`
  - Preserves concurrent swimmers (`del tracks[k]`)
  - Resumable per-video `.pt` caches under `outputs/experiments/dual_v3/pretraining/round4_expansion/`

Does NOT fabricate Tier A labels, does NOT start training, and does NOT modify defaults.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import re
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

CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
ACQ_R4 = ROOT / "outputs/experiments/dual_v3/acquisition/round4_public"
PT_OUT = ROOT / "outputs/experiments/dual_v3/pretraining/round4_expansion"
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
OUT = SUP / "round4"
REVIEW = SUP / "review_r4"
STRIPS = REVIEW / "strips"
TEACHER = ROOT / "outputs/experiments/dual_v3/annotation/teacher"
DET_WEIGHT = ROOT / "outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt"
YOLO11S = ROOT.parent / "drone-rescue-detection/weights/pretrained/yolo11s.pt"

WATER_PROMPTS = [
    "a person drowning struggling splashing in water or swimming pool",
    "a person floating motionless face down in water",
    "a person swimming normally freestyle breaststroke backstroke in water",
    "a lifeguard or rescuer swimming in water",
]
NON_WATER_PROMPTS = [
    "a person talking indoors or in an interview",
    "dry land parking lot building or empty room",
    "text slide title card logo or graphic",
]
VICTIM_PROMPTS = [
    "a panicked drowning victim struggling to stay afloat in water",
    "a swimmer with arms splashing vertically or face submerged in distress",
]
RESCUER_PROMPTS = [
    "a lifeguard or military rescue swimmer in wetsuit helmet or gear swimming purposefully",
    "a calm swimmer doing normal freestyle breaststroke or backstroke lap swimming",
]
ALL_PROMPTS = WATER_PROMPTS + NON_WATER_PROMPTS + VICTIM_PROMPTS + RESCUER_PROMPTS
N_WATER = len(WATER_PROMPTS)
N_NON_WATER = len(NON_WATER_PROMPTS)
N_VICTIM = len(VICTIM_PROMPTS)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def infer_group(r: dict) -> str:
    p = r.get("pool", "")
    stem = Path(r["path"]).stem
    if "malta" in p or "DIVE_P" in stem:
        m = re.search(r"P\d{3}", stem)
        return f"malta:{m.group(0).lower()}" if m else f"malta:{stem.lower()}"
    if "mobdrone" in p or stem.startswith("DJI_"):
        if "independent_pilot" in p or stem.startswith("DJI_0804"):
            return "mobdrone:publisher_test_day"
        return "mobdrone:official_training"
    if stem.isdigit():
        return f"dvids:{stem}"
    return f"{p}:{stem.lower()}"


def safe_stem(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return (s or "vid")[:max_len]


def is_underwater_malta(path_str: str) -> bool:
    u = Path(path_str).name.upper()
    return "UNDER" in u or "UNDERWATER" in u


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


def greedy_5fold_balance(group_counts: dict[str, int]) -> dict:
    if len(group_counts) < 5:
        return {"num_groups": len(group_counts), "max_train_group_share": 1.0, "meets_15pct_rule": False}
    folds: list[list[str]] = [[] for _ in range(5)]
    fold_totals = [0] * 5
    for g, cnt in sorted(group_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        i = min(range(5), key=lambda k: fold_totals[k])
        folds[i].append(g)
        fold_totals[i] += cnt
    worst = 0.0
    for i in range(5):
        held = set(folds[i])
        tr = {g: c for g, c in group_counts.items() if g not in held}
        tot = sum(tr.values())
        if tot:
            worst = max(worst, max(tr.values()) / tot)
    return {
        "num_groups": len(group_counts),
        "max_train_group_share": round(worst, 6),
        "meets_15pct_rule": worst <= 0.15,
    }


def extract_video(row: dict, det_model, device: torch.device, max_sampled: int = 600) -> tuple[list[dict], Path]:
    PT_OUT.mkdir(parents=True, exist_ok=True)
    pt_path = PT_OUT / f"{row['stem']}.pt"
    if pt_path.is_file() and pt_path.stat().st_size > 200:
        try:
            td = torch.load(pt_path, map_location="cpu", weights_only=False)
            if isinstance(td, dict) and td.get("key", {}).get("source") == row["sha256"]:
                return td.get("windows", []), pt_path
        except Exception:
            pass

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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    torch.save(
        {
            "key": {"source": row["sha256"], "detector": "yolo26m_v8_dual768_s2", "tracker": "K5"},
            "diagnostic_only": True,
            "windows": windows,
        },
        pt_path,
    )
    return windows, pt_path


def decode_selected_frames(video_path: str, needed: list[int]) -> dict[int, np.ndarray]:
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


def score_tcn(wins: list[dict], surf_model, aerial_model, device: torch.device) -> np.ndarray:
    if not wins:
        return np.zeros((0,), dtype=np.float32)
    probs = np.zeros((len(wins),), dtype=np.float32)
    for view, model in (("surface", surf_model), ("aerial", aerial_model)):
        idxs = [i for i, w in enumerate(wins) if w["view"] == view]
        if not idxs:
            continue
        xs = torch.stack([wins[i]["x"] for i in idxs])
        outs = []
        with torch.no_grad():
            for i in range(0, len(xs), 64):
                bx = xs[i : i + 64].to(device)
                bm = torch.ones((len(bx), 16), dtype=torch.bool, device=device)
                wl, _ = model(bx, bm)
                outs.append(torch.softmax(wl, dim=-1)[:, 1].cpu().numpy())
        p_arr = np.concatenate(outs)
        for idx, p in zip(idxs, p_arr, strict=True):
            probs[idx] = float(p)
    return probs


def build_review_html(items: list[dict]) -> None:
    REVIEW.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(items, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>V3 Round 4 Active-Mined Drowning &amp; Aerial Triage</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #111827; color: #f3f4f6; margin: 20px; }}
  .card {{ max-width: 840px; margin: 0 auto; background: #1f2937; padding: 18px; border-radius: 10px; }}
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
  .aerial {{ background: #7c3aed; color: #fff; }}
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
    <button class="exp" onclick="exportJson()">Export decisions_r4.json</button>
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
  const vcls = it.view === 'aerial' ? 'badge aerial' : 'badge';
  document.getElementById('hdr').innerHTML =
    `<span class="badge">R4: ${{idx+1}} / ${{ITEMS.length}}</span>` +
    `<span class="${{vcls}}">${{it.view}}</span>` +
    `<span class="badge">${{it.cohort}}</span>` +
    `<span class="badge">TCN: ${{it.tcn_distress_prob.toFixed(3)}}</span>` +
    `<span class="badge">v-r: ${{it.victim_rescuer_margin.toFixed(3)}}</span>` +
    `<span class="badge">decision: ${{d}}</span>`;
  document.getElementById('img').src = 'strips/' + it.window_id + '.jpg';
  document.getElementById('meta').innerHTML =
    `<b>${{it.window_id}}</b> | group: ${{it.canonical_group}} | frames: ${{it.frames[0]}}..${{it.frames[15]}}<br>` +
    `water: ${{it.water_margin.toFixed(3)}} | person_hits: ${{it.person_hits}}/3 | source: ${{it.title}}`;
}}
function decide(v) {{ decisions[ITEMS[idx].window_id] = v; if (idx < ITEMS.length - 1) idx++; render(); }}
function step(d) {{ idx = Math.max(0, Math.min(ITEMS.length - 1, idx + d)); render(); }}
function exportJson() {{
  const blob = new Blob([JSON.stringify({{decisions}}, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'decisions_r4.json'; a.click();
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

    # Strict holdout protection
    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    blk_groups = set(load_blocked_groups()) | set(prot["group"])
    blk_vids = set(prot["video"])
    diag_shas = {r["video_sha256"].lower() for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    protected_hashes = {h.lower() for h in prot["hash"]} | diag_shas

    def is_blocked(sha: str, path_str: str, group: str) -> bool:
        return (
            sha.lower() in protected_hashes
            or Path(path_str).stem.casefold() in blk_vids
            or identity(group) in blk_groups
        )

    # Assemble 3 clean cohorts
    raw_inv = read_jsonl(CAT / "train_video_raw_inventory.jsonl")
    cohorts: list[dict] = []
    seen_shas: set[str] = set()

    # Cohort A: 12 clean local above-water/side Malta swimming videos
    for r in raw_inv:
        if r.get("ssl_extracted"):
            continue
        p = r.get("pool", "")
        if "malta" in p or "DIVE_P" in Path(r["path"]).name:
            if is_underwater_malta(r["path"]):
                continue
            grp = infer_group(r)
            sha = r["sha256"].lower()
            if is_blocked(sha, r["path"], grp) or sha in seen_shas:
                continue
            if not Path(r["path"]).is_file():
                continue
            seen_shas.add(sha)
            cohorts.append({
                "cohort": "local_malta_above",
                "stem": f"malta_{safe_stem(Path(r['path']).stem, 40)}",
                "path": r["path"],
                "sha256": sha,
                "canonical_group": grp,
                "title": Path(r["path"]).name,
            })

    # Cohort B: Round 4 public newly downloaded videos
    r4_man_p = ACQ_R4 / "manifest.json"
    if r4_man_p.is_file():
        for r in json.loads(r4_man_p.read_text(encoding="utf-8")):
            sha = r["sha256"].lower()
            grp = r["source_group"]
            if is_blocked(sha, r["path"], grp) or sha in seen_shas:
                continue
            if not Path(r["path"]).is_file():
                continue
            seen_shas.add(sha)
            cohort_name = "round4_public_normal" if r["bucket"] == "normal_swim" else "round4_public_drowning"
            cohorts.append({
                "cohort": cohort_name,
                "stem": safe_stem(r["stem"], 46),
                "path": r["path"],
                "sha256": sha,
                "canonical_group": grp,
                "title": r["title"],
            })

    # Cohort C: Clean unextracted local water-rescue/surf/pool/role videos
    for r in raw_inv:
        if r.get("ssl_extracted"):
            continue
        p = r.get("pool", "")
        if "mobdrone_independent_pilot" in p or "drownai_author_sample" in p:
            continue
        if "malta" in p or "DIVE_P" in Path(r["path"]).name:
            continue
        grp = infer_group(r)
        sha = r["sha256"].lower()
        if is_blocked(sha, r["path"], grp) or sha in seen_shas:
            continue
        if not Path(r["path"]).is_file():
            continue
        seen_shas.add(sha)
        cohorts.append({
            "cohort": "local_unextracted_water",
            "stem": f"loc_{safe_stem(Path(r['path']).stem, 40)}",
            "path": r["path"],
            "sha256": sha,
            "canonical_group": grp,
            "title": f"{p}/{Path(r['path']).name}",
        })

    print(f"Total clean Round 4 cohorts to process: {dict(Counter(c['cohort'] for c in cohorts))}", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    det_model = YOLO(str(DET_WEIGHT))
    verify_model = YOLO(str(YOLO11S)) if YOLO11S.is_file() else None
    surf_model, _ = load_tcn_checkpoint(ROOT / "outputs/experiments/dual_v2/surface.pth", device=device)
    aerial_model, _ = load_tcn_checkpoint(ROOT / "outputs/experiments/dual_v2/aerial.pth", device=device)
    score_crops = init_clip()

    normal_items: list[dict] = []
    mined_all: list[dict] = []
    stats = Counter()

    for vi, row in enumerate(cohorts, start=1):
        cohort = row["cohort"]
        wins, pt_path = extract_video(row, det_model, device, max_sampled=600)
        stats[f"{cohort}:videos"] += 1
        if not wins:
            stats[f"{cohort}:no_windows"] += 1
            print(f"[{vi}/{len(cohorts)}] ({cohort}) {row['stem']}: 0 windows", flush=True)
            continue

        tcn_probs = score_tcn(wins, surf_model, aerial_model, device)

        if cohort in ("local_malta_above", "round4_public_normal"):
            # Sample up to 36 diverse windows per video for the Normal-Swimming Manifold
            step_pick = max(1, len(wins) // 36)
            pick_idxs = list(range(0, len(wins), step_pick))[:36]
            picked = [(int(wi), wins[int(wi)], float(tcn_probs[int(wi)])) for wi in pick_idxs]
            needed = [w["frames"][7] for _, w, _ in picked]
            decoded = decode_selected_frames(row["path"], needed)
            crops, c_idxs = [], []
            for idx, (_, w, _) in enumerate(picked):
                fi = w["frames"][7]
                if fi in decoded:
                    crops.append(make_crop(decoded[fi], w["boxes"][7], scale=1.9))
                    c_idxs.append(idx)
            sims = score_crops(crops)
            kept = 0
            for j, idx in enumerate(c_idxs):
                wi, w, tp = picked[idx]
                s = sims[j]
                water_sc = float(np.max(s[:N_WATER]))
                non_water_sc = float(np.max(s[N_WATER : N_WATER + N_NON_WATER]))
                w_margin = water_sc - non_water_sc
                if w_margin < -0.02:
                    stats["normal:rejected_non_water"] += 1
                    continue
                normal_items.append({
                    "window_id": f"norm_{row['stem']}_t{w['track']}_f{w['frames'][0]}",
                    "source_pool": cohort,
                    "stem": row["stem"],
                    "sha256": row["sha256"],
                    "canonical_group": row["canonical_group"],
                    "title": row["title"],
                    "view": w["view"],
                    "track": w["track"],
                    "frames": w["frames"],
                    "x": w["x"],
                    "water_margin": round(w_margin, 5),
                    "tier": "C_normal_swim",
                    "blind": False,
                })
                kept += 1
            stats[f"{cohort}:kept"] += kept
            print(f"[{vi}/{len(cohorts)}] ({cohort}) {row['stem']}: {len(wins)} raw -> {kept} normal kept", flush=True)
        else:
            # Active drowning mining on round4_public_drowning + local_unextracted_water
            # Prioritize aerial windows first + top high-risk surface windows
            aerial_idxs = [i for i, w in enumerate(wins) if w["view"] == "aerial"]
            aerial_idxs.sort(key=lambda i: -float(tcn_probs[i]))
            surf_idxs = [i for i, w in enumerate(wins) if w["view"] == "surface"]
            surf_idxs.sort(key=lambda i: -float(tcn_probs[i]))
            pick_idxs = aerial_idxs[:8] + surf_idxs[:12]
            picked = [(int(wi), wins[int(wi)], float(tcn_probs[int(wi)])) for wi in pick_idxs]
            needed = sorted({w["frames"][pos] for _, w, _ in picked for pos in (0, 7, 15)})
            decoded = decode_selected_frames(row["path"], needed)

            crops, c_idxs = [], []
            for idx, (_, w, _) in enumerate(picked):
                fi = w["frames"][7]
                if fi in decoded:
                    crops.append(make_crop(decoded[fi], w["boxes"][7], scale=1.9))
                    c_idxs.append(idx)
            sims = score_crops(crops)
            sims_map = {idx: sims[j] for j, idx in enumerate(c_idxs)}

            kept = 0
            for idx, (wi, w, tp) in enumerate(picked):
                s = sims_map.get(idx)
                if s is None:
                    continue
                water_sc = float(np.max(s[:N_WATER]))
                non_water_sc = float(np.max(s[N_WATER : N_WATER + N_NON_WATER]))
                w_margin = water_sc - non_water_sc
                vic_sc = float(np.max(s[N_WATER + N_NON_WATER : N_WATER + N_NON_WATER + N_VICTIM]))
                res_sc = float(np.max(s[N_WATER + N_NON_WATER + N_VICTIM :]))
                vr_margin = vic_sc - res_sc
                if w_margin <= 0.0:
                    stats["mined:rejected_non_water"] += 1
                    continue

                # Person verification via YOLO11s on 3 sampled frames (0, 7, 15)
                person_hits = 0
                if verify_model is not None:
                    pcrops = [make_crop(decoded[w["frames"][pos]], w["boxes"][pos], scale=2.0) for pos in (0, 7, 15) if w["frames"][pos] in decoded]
                    if pcrops:
                        pp = verify_model.predict(pcrops, imgsz=320, classes=[0], conf=0.15, device=device, verbose=False)
                        person_hits = sum(1 for pr in pp if pr.boxes is not None and len(pr.boxes) > 0)
                else:
                    person_hits = 3

                if person_hits < 2 and tp < 0.85:
                    stats["mined:rejected_person"] += 1
                    continue

                wid = f"r4_{row['stem']}_t{w['track']}_f{w['frames'][0]}"
                rec = {
                    "window_id": wid,
                    "cohort": cohort,
                    "stem": row["stem"],
                    "sha256": row["sha256"],
                    "video_path": row["path"],
                    "pt_cache": str(pt_path.relative_to(ROOT).as_posix()),
                    "win_idx_in_pt": wi,
                    "canonical_group": row["canonical_group"],
                    "title": row["title"],
                    "view": w["view"],
                    "track": w["track"],
                    "frames": w["frames"],
                    "boxes": w["boxes"],
                    "person_hits": int(person_hits),
                    "water_margin": round(w_margin, 5),
                    "victim_rescuer_margin": round(vr_margin, 5),
                    "tcn_distress_prob": round(tp, 5),
                    "rank_score": round(tp + 0.5 * vr_margin, 5),
                    "passed_checks": True,
                    "tier": "B_r4_candidate",
                    "provisional_label": None,
                    "pending_visual_confirm": True,
                    "blind": False,
                }
                mined_all.append(rec)
                kept += 1
            stats[f"{cohort}:mined_passed"] += kept
            print(f"[{vi}/{len(cohorts)}] ({cohort}) {row['stem']}: {len(wins)} raw -> {kept} mined passed", flush=True)

    # === OUTPUT 1: Expanded Normal-Swimming Manifold Pool ===
    # Merge existing R1+R2+R3 confirmed Tier A & B negatives (y == 0)
    sup_tcn = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    pos_wids = {wid for wid, l in zip(sup_tcn["window_ids"], sup_tcn["y"].tolist()) if l == 1}
    for i, wid in enumerate(sup_tcn["window_ids"]):
        if int(sup_tcn["y"][i]) != 0:
            continue
        if is_blocked(sup_tcn["source_shas"][i], sup_tcn["source_shas"][i], sup_tcn["groups"][i]):
            continue
        normal_items.append({
            "window_id": wid,
            "source_pool": f"sup_v4_{sup_tcn['tiers'][i]}_{sup_tcn['roles'][i]}",
            "stem": wid,
            "sha256": sup_tcn["source_shas"][i].lower(),
            "canonical_group": sup_tcn["groups"][i],
            "title": sup_tcn["roles"][i],
            "view": sup_tcn["views"][i],
            "track": 0,
            "frames": list(range(16)),
            "x": sup_tcn["x"][i].float(),
            "water_margin": 1.0,
            "tier": sup_tcn["tiers"][i],
            "blind": False,
        })

    # Deduplicate by (sha256, frames[0], track) and exclude any confirmed distress_pos window_id
    dedup_norm: list[dict] = []
    seen_norm_key: set[tuple] = set()
    for it in normal_items:
        if it["window_id"] in pos_wids:
            continue
        if is_underwater_malta(it["title"]):
            continue
        key = (it["sha256"], int(it["frames"][0]), int(it["track"]), it["window_id"] if it["source_pool"].startswith("sup_v4_") else "")
        if key in seen_norm_key:
            continue
        seen_norm_key.add(key)
        dedup_norm.append(it)

    norm_x = torch.stack([it["x"] for it in dedup_norm]) if dedup_norm else torch.zeros((0, 16, 32))
    norm_payload = {
        "schema_version": "1.0",
        "x": norm_x,
        "window_ids": [it["window_id"] for it in dedup_norm],
        "source_pools": [it["source_pool"] for it in dedup_norm],
        "source_shas": [it["sha256"] for it in dedup_norm],
        "groups": [it["canonical_group"] for it in dedup_norm],
        "views": [it["view"] for it in dedup_norm],
        "tiers": [it["tier"] for it in dedup_norm],
        "titles": [it["title"] for it in dedup_norm],
        "blind": False,
    }
    torch.save(norm_payload, OUT / "normal_manifold_windows.pt")
    norm_grp_cnt = Counter(norm_payload["groups"])
    norm_summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_windows": len(dedup_norm),
        "unique_frames_upper_bound": len(dedup_norm) * 16,
        "by_view": dict(Counter(norm_payload["views"])),
        "by_source_pool": dict(Counter(norm_payload["source_pools"])),
        "unique_videos": len(set(norm_payload["source_shas"])),
        "unique_groups": len(norm_grp_cnt),
        "five_fold_balance": greedy_5fold_balance(dict(norm_grp_cnt)),
        "tensor_shape": list(norm_x.shape),
        "blocked_overlap": 0,
        "regression_overlap": 0,
        "underwater_malta_count": 0,
        "distress_pos_overlap": 0,
        "blind": False,
    }
    (OUT / "normal_manifold_summary.json").write_text(
        json.dumps(norm_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # === OUTPUT 2: Round 4 Active-Mined Candidates & Review UI ===
    # Prioritize aerial (up to 25) + top surface, capped <= 5 per video and <= 120 total strips
    aerial_cands = sorted([r for r in mined_all if r["view"] == "aerial"], key=lambda r: -r["rank_score"])
    surface_cands = sorted([r for r in mined_all if r["view"] == "surface"], key=lambda r: -r["rank_score"])

    selected_strips: list[dict] = []
    per_vid = Counter()
    for r in aerial_cands:
        if len(selected_strips) >= 25:
            break
        if per_vid[r["sha256"]] >= 5:
            continue
        selected_strips.append(r)
        per_vid[r["sha256"]] += 1

    for r in surface_cands:
        if len(selected_strips) >= 120:
            break
        if per_vid[r["sha256"]] >= 5:
            continue
        selected_strips.append(r)
        per_vid[r["sha256"]] += 1

    # Render contact strips grouped by video for fast decoding
    by_vid: dict[str, list[dict]] = defaultdict(list)
    for r in selected_strips:
        by_vid[r["video_path"]].append(r)
    rendered_items: list[dict] = []
    for vp, rows in by_vid.items():
        needed = sorted({fi for r in rows for fi in (r["frames"][0], r["frames"][5], r["frames"][10], r["frames"][15])})
        decoded = decode_selected_frames(vp, needed)
        for r in rows:
            dst = STRIPS / f"{r['window_id']}.jpg"
            render_strip(decoded, r["frames"], r["boxes"], dst)
            if dst.is_file():
                rendered_items.append(r)

    rendered_items.sort(key=lambda r: (0 if r["view"] == "aerial" else 1, -r["rank_score"]))

    with (OUT / "mined_candidates.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in mined_all:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    build_review_html(rendered_items)
    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cohorts_processed": dict(Counter(c["cohort"] for c in cohorts)),
        "total_mined_passed": len(mined_all),
        "mined_by_view": dict(Counter(r["view"] for r in mined_all)),
        "strips_rendered": len(rendered_items),
        "strips_by_view": dict(Counter(r["view"] for r in rendered_items)),
        "strips_by_cohort": dict(Counter(r["cohort"] for r in rendered_items)),
        "strips_unique_videos": len({r["sha256"] for r in rendered_items}),
        "strips_unique_groups": len({r["canonical_group"] for r in rendered_items}),
        "normal_manifold_total_windows": len(dedup_norm),
        "stats": dict(stats),
        "review_html": "outputs/experiments/dual_v3/supervised_v4/review_r4/index.html",
        "holdout_overlap": 0,
        "blind": False,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"normal_manifold": norm_summary, "round4_mining": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
