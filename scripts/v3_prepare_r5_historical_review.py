"""Prepare Round 5 fast-review UI for the 152 historical R01 auto-distress candidate tracks.

Reads:
  - outputs/experiments/dual_v3/registry/tracks.jsonl (batch == 'R01')
  - outputs/experiments/dual_v2/motion.pt & tracks.jsonl
  - outputs/experiments/dual_v3/registry/dataset_catalog/train_video_raw_inventory.jsonl

Writes strictly under:
  - outputs/experiments/dual_v3/pretraining/r5_historical/<sha[:16]>.pt
  - outputs/experiments/dual_v3/supervised_v4/round5/{historical_windows.jsonl, track_to_windows.json, summary.json}
  - outputs/experiments/dual_v3/supervised_v4/review_r5/{index.html, strips/*.jpg}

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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.historical_holdouts import identity, protection
from scripts.train_video_clip_head import load_blocked_groups

REG = ROOT / "outputs/experiments/dual_v3/registry"
CAT = REG / "dataset_catalog"
V2 = ROOT / "outputs/experiments/dual_v2"
PT_OUT = ROOT / "outputs/experiments/dual_v3/pretraining/r5_historical"
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
OUT = SUP / "round5"
REVIEW = SUP / "review_r5"
STRIPS = REVIEW / "strips"


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def infer_group(path_str: str, sha: str, grp_by_sha: dict[str, str]) -> str:
    if sha in grp_by_sha:
        return grp_by_sha[sha]
    stem = Path(path_str).stem
    if stem.startswith("DJI_"):
        return "mobdrone:official_training"
    if "DIVE_P" in stem:
        m = re.search(r"P\d{3}", stem)
        return f"malta:{m.group(0).lower()}" if m else f"malta:{stem.lower()}"
    if stem.isdigit():
        return f"dvids:{stem}"
    return f"r5:{stem.lower()}"


def parse_anchors(raw_anchors) -> list[list[float]]:
    if isinstance(raw_anchors, str):
        pts = json.loads(raw_anchors)
    else:
        pts = raw_anchors or []
    out = []
    for p in pts:
        if len(p) == 5:
            out.append([float(v) for v in p])
    out.sort(key=lambda a: a[0])
    return out


def interp_box_from_anchors(anchors: list[list[float]], t_sec: float) -> list[float]:
    if not anchors:
        return [0.25, 0.25, 0.75, 0.75]
    if t_sec <= anchors[0][0]:
        b = anchors[0][1:]
    elif t_sec >= anchors[-1][0]:
        b = anchors[-1][1:]
    else:
        b = anchors[-1][1:]
        for a0, a1 in zip(anchors, anchors[1:]):
            if a0[0] <= t_sec <= a1[0]:
                dt = max(a1[0] - a0[0], 1e-6)
                alpha = (t_sec - a0[0]) / dt
                b = [a0[i] + alpha * (a1[i] - a0[i]) for i in range(1, 5)]
                break
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in b]
    if x2 <= x1:
        x2 = min(1.0, x1 + 0.02)
    if y2 <= y1:
        y2 = min(1.0, y1 + 0.02)
    return [x1, y1, x2, y2]


def make_tile(frame: np.ndarray, box: list[float], scale: float, min_side: float, fi: int, t_sec: float) -> np.ndarray:
    h, w = frame.shape[:2]
    vis = frame.copy()
    x1, y1, x2, y2 = box
    cv2.rectangle(vis, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 220, 255), 2)
    cx, cy = (x1 + x2) * w / 2.0, (y1 + y2) * h / 2.0
    side = max(min_side, scale * max((x2 - x1) * w, (y2 - y1) * h))
    l = max(0, int(cx - side / 2.0))
    t = max(0, int(cy - side / 2.0))
    r = min(w, int(cx + side / 2.0))
    b = min(h, int(cy + side / 2.0))
    crop = vis[t:b, l:r] if (r > l and b > t) else vis
    tile = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, f"f{fi} t={t_sec:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def build_review_html(items: list[dict]) -> None:
    REVIEW.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(items, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>V3 Round 5 Historical R01 Distress Candidate Review</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #111827; color: #f3f4f6; margin: 20px; }}
  .card {{ max-width: 880px; margin: 0 auto; background: #1f2937; padding: 18px; border-radius: 10px; }}
  img {{ width: 100%; border-radius: 6px; border: 1px solid #374151; }}
  .meta {{ font-size: 13px; color: #d1d5db; margin: 10px 0; line-height: 1.5; }}
  .btns {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }}
  button {{ padding: 8px 14px; border: 0; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  .b1 {{ background: #ef4444; color: #fff; }}
  .b2 {{ background: #10b981; color: #fff; }}
  .b3 {{ background: #3b82f6; color: #fff; }}
  .b4 {{ background: #6b7280; color: #fff; }}
  .nav {{ background: #374151; color: #f3f4f6; }}
  .rst {{ background: #7f1d1d; color: #fca5a5; }}
  .exp {{ background: #f59e0b; color: #111; margin-left: auto; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:4px; background:#374151; font-size:12px; margin-right:6px; margin-bottom:4px; }}
  .aerial {{ background: #7c3aed; color: #fff; }}
  .tally {{ font-size: 12px; color: #9ca3af; margin-top: 8px; }}
</style>
</head>
<body>
<div class="card">
  <div id="hdr"></div>
  <img id="img" src="" alt="contact strip">
  <div class="meta" id="meta"></div>
  <div class="tally" id="tally"></div>
  <div class="btns">
    <button class="b1" onclick="decide('distress_pos')">[1] 溺水/遇险正例 (distress_pos)</button>
    <button class="b2" onclick="decide('normal_swim_neg')">[2] 正常游泳 (normal_swim_neg)</button>
    <button class="b3" onclick="decide('rescuer_neg')">[3] 救援人员 (rescuer_neg)</button>
    <button class="b4" onclick="decide('reject')">[4] 剔除/不清晰/非水域 (reject)</button>
  </div>
  <div class="btns">
    <button class="nav" onclick="step(-1)">&larr; Prev</button>
    <button class="nav" onclick="step(1)">Next &rarr;</button>
    <button class="rst" onclick="resetAll()">清空进度</button>
    <button class="exp" onclick="exportJson()">Export decisions_r5.json</button>
  </div>
</div>
<script>
const ITEMS = {data_json};
const STORE_KEY = 'dual_v3_decisions_r5_v1';
let decisions = {{}};
try {{ decisions = JSON.parse(localStorage.getItem(STORE_KEY) || '{{}}') || {{}}; }} catch (e) {{ decisions = {{}}; }}
let idx = 0;
function save() {{ try {{ localStorage.setItem(STORE_KEY, JSON.stringify(decisions)); }} catch (e) {{}} }}
function updateTally() {{
  const c = {{distress_pos:0, normal_swim_neg:0, rescuer_neg:0, reject:0}};
  for (const it of ITEMS) {{
    const d = decisions[it.track_key];
    if (d && c[d] !== undefined) c[d]++;
  }}
  const done = c.distress_pos + c.normal_swim_neg + c.rescuer_neg + c.reject;
  document.getElementById('tally').textContent =
    `已完成 ${{done}}/${{ITEMS.length}} | 正例:${{c.distress_pos}} 正常:${{c.normal_swim_neg}} 救援:${{c.rescuer_neg}} 剔除:${{c.reject}} 待审:${{ITEMS.length-done}}（自动保存至浏览器 localStorage）`;
}}
function render() {{
  if (!ITEMS.length) {{ document.getElementById('hdr').textContent = 'No strips'; return; }}
  const it = ITEMS[idx];
  const d = decisions[it.track_key] || 'undecided';
  const vcls = it.view === 'aerial' ? 'badge aerial' : 'badge';
  document.getElementById('hdr').innerHTML =
    `<span class="badge">R5: ${{idx+1}} / ${{ITEMS.length}}</span>` +
    `<span class="${{vcls}}">${{it.view}}</span>` +
    `<span class="badge">${{it.canonical_group}}</span>` +
    `<span class="badge">windows: ${{it.mapped_windows}}</span>` +
    `<span class="badge">decision: ${{d}}</span>`;
  document.getElementById('img').src = 'strips/' + it.track_key + '.jpg';
  document.getElementById('meta').innerHTML =
    `<b>${{it.track_key}}</b> | frames: ${{it.first}}..${{it.stop}} | source: ${{it.source_name}}`;
  updateTally();
}}
function decide(v) {{ decisions[ITEMS[idx].track_key] = v; save(); if (idx < ITEMS.length - 1) idx++; render(); }}
function step(d) {{ idx = Math.max(0, Math.min(ITEMS.length - 1, idx + d)); render(); }}
function resetAll() {{ if (confirm('确认清空 R5 全部复核进度？')) {{ decisions = {{}}; save(); idx = 0; render(); }} }}
function exportJson() {{
  const blob = new Blob([JSON.stringify({{decisions}}, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'decisions_r5.json'; a.click();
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
    PT_OUT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    STRIPS.mkdir(parents=True, exist_ok=True)

    # Strict holdout protection
    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    blk_g = set(load_blocked_groups()) | set(prot["group"])
    blk_v = set(prot["video"])
    diag_shas = {r["video_sha256"].lower() for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    blk_h = {h.lower() for h in prot["hash"]} | diag_shas

    # Maps
    sha_to_path: dict[str, str] = {}
    for r in read_jsonl(CAT / "train_video_raw_inventory.jsonl"):
        sha = str(r.get("sha256", "")).lower()
        p = r.get("path", "")
        if sha and p and Path(p).is_file():
            sha_to_path[sha] = str(Path(p).resolve())

    grp_by_sha: dict[str, str] = {}
    for r in read_jsonl(V2 / "tracks.jsonl"):
        sha = str(r.get("source_sha256", "")).lower()
        cg = r.get("canonical_group") or r.get("group")
        if sha and cg:
            grp_by_sha[sha] = str(cg)

    # Existing confirmed R1-R4 window keys for deduplication
    existing_keys: set[tuple[str, int, int]] = set()
    sup_tcn = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sup_wids = set(sup_tcn["window_ids"])
    for jp in (
        SUP / "screened_windows.jsonl",
        SUP / "round2/mined_windows.jsonl",
        SUP / "round3/civilian_windows.jsonl",
        SUP / "round4/mined_candidates.jsonl",
    ):
        for r in read_jsonl(jp):
            if r.get("window_id") in sup_wids and r.get("frames"):
                existing_keys.add((str(r["sha256"]).lower(), int(r["frames"][0]), int(r.get("track", 0))))

    # Load dual_v2/motion.pt windows indexed by (sha, track_id_str)
    mpt = torch.load(V2 / "motion.pt", map_location="cpu", weights_only=False)
    parts = mpt["features"].split(mpt["lengths"].tolist())
    wins_by_track: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for i, feat in enumerate(parts):
        if tuple(feat.shape) != (16, 32) or not torch.isfinite(feat).all():
            continue
        sha = str(mpt["source_sha256"][i]).lower()
        tid = str(mpt["track_ids"][i])
        fids = [int(f) for f in mpt["frame_ids"][i]]
        wins_by_track[(sha, tid)].append({
            "x": feat.detach().cpu().float(),
            "frames": fids,
            "view": str(mpt["views"][i]),
            "label": int(mpt["labels"][i]),
        })

    # Load R01 tracks
    r01_raw = [r for r in read_jsonl(REG / "tracks.jsonl") if r.get("batch") == "R01"]
    stats = Counter()
    clean_tracks: list[dict] = []
    for r in r01_raw:
        sha = str(r["source_sha256"]).lower()
        vp = sha_to_path.get(sha, "")
        if not vp:
            stats["missing_video"] += 1
            continue
        cg = infer_group(vp, sha, grp_by_sha)
        if sha in blk_h or Path(vp).stem.casefold() in blk_v or identity(cg) in blk_g:
            stats["blocked_skipped"] += 1
            continue
        anchors = parse_anchors(r.get("anchors"))
        tk = f"r5_{sha[:8]}_t{r['id']}_{r['first']}_{r['stop']}"
        clean_tracks.append({
            "track_key": tk,
            "sha256": sha,
            "video_path": vp,
            "source_name": Path(vp).name,
            "canonical_group": cg,
            "track_id": str(r["id"]),
            "view": str(r["view"]),
            "first": int(r["first"]),
            "stop": int(r["stop"]),
            "anchors": anchors,
        })

    # Group by video so each video is opened only once
    by_vid: dict[str, list[dict]] = defaultdict(list)
    for t in clean_tracks:
        by_vid[t["video_path"]].append(t)

    hist_rows: list[dict] = []
    track_to_wids: dict[str, list[str]] = {}
    review_items: list[dict] = []

    for vp, tracks in sorted(by_vid.items()):
        sha = tracks[0]["sha256"]
        cap = cv2.VideoCapture(vp)
        if not cap.isOpened():
            stats["video_open_error"] += len(tracks)
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not (5.0 <= fps <= 120.0):
            fps = 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        max_fi = max(n_frames - 1, 0) if n_frames > 0 else 10**9

        pt_windows: list[dict] = []
        decode_req: dict[str, list[tuple[int, float, list[float]]]] = {}

        for t in tracks:
            cand_w = [
                w for w in wins_by_track.get((sha, t["track_id"]), [])
                if w["frames"][-1] >= t["first"] and w["frames"][0] <= t["stop"]
            ]
            # Sort by first frame and deduplicate against existing R1-R4 windows
            cand_w.sort(key=lambda w: w["frames"][0])
            cand_w = [
                w for w in cand_w
                if (sha, w["frames"][0], int(t["track_id"]) if t["track_id"].isdigit() else 0) not in existing_keys
            ]
            # Pick up to 4 evenly spaced windows per track
            if len(cand_w) > 4:
                idxs = np.linspace(0, len(cand_w) - 1, 4, dtype=int).tolist()
                picked_w = [cand_w[i] for i in idxs]
            else:
                picked_w = cand_w

            wids: list[str] = []
            tr_int = int(t["track_id"]) if t["track_id"].isdigit() else 0
            for w in picked_w:
                boxes = [interp_box_from_anchors(t["anchors"], fi / fps) for fi in w["frames"]]
                wi = len(pt_windows)
                pt_windows.append({
                    "x": w["x"],
                    "frames": w["frames"],
                    "boxes": boxes,
                    "track": tr_int,
                    "view": t["view"],
                })
                wid = f"{t['track_key']}_f{w['frames'][0]}"
                wids.append(wid)
                hist_rows.append({
                    "window_id": wid,
                    "track_key": t["track_key"],
                    "sha256": sha,
                    "video_path": vp,
                    "pt_cache": str((PT_OUT / f"{sha[:16]}.pt").relative_to(ROOT).as_posix()),
                    "win_idx_in_pt": wi,
                    "canonical_group": t["canonical_group"],
                    "title": t["source_name"],
                    "view": t["view"],
                    "track": tr_int,
                    "frames": w["frames"],
                    "boxes": boxes,
                    "passed_checks": True,
                    "tier": "B_r5_historical_candidate",
                    "provisional_label": None,
                    "pending_visual_confirm": True,
                    "blind": False,
                })
            track_to_wids[t["track_key"]] = wids
            if not wids:
                stats["tracks_no_motion_window"] += 1

            # Choose 4 evenly spaced anchor timestamps for crisp contact strip
            anc = t["anchors"]
            if len(anc) >= 4:
                a_idxs = np.linspace(0, len(anc) - 1, 4, dtype=int).tolist()
                pts = [(max(0, min(max_fi, int(round(anc[i][0] * fps)))), anc[i][0], anc[i][1:]) for i in a_idxs]
            elif anc:
                pts = [(max(0, min(max_fi, int(round(a[0] * fps)))), a[0], a[1:]) for a in anc]
                while len(pts) < 4:
                    pts.append(pts[-1])
            else:
                fs = np.linspace(t["first"], t["stop"], 4, dtype=int).tolist()
                pts = [(max(0, min(max_fi, int(f))), f / fps, [0.25, 0.25, 0.75, 0.75]) for f in fs]
            decode_req[t["track_key"]] = pts

        # Save per-video .pt cache
        if pt_windows:
            torch.save(
                {"key": {"source": sha, "origin": "dual_v2_motion_pt_r01"}, "diagnostic_only": True, "windows": pt_windows},
                PT_OUT / f"{sha[:16]}.pt",
            )

        # Decode all needed frames sequentially for this video
        needed = sorted({fi for pts in decode_req.values() for fi, _, _ in pts})
        decoded: dict[int, np.ndarray] = {}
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
        cap.release()

        for t in tracks:
            scale = 3.0 if t["view"] == "aerial" else 2.1
            min_side = 72.0 if t["view"] == "aerial" else 64.0
            tiles = []
            for fi, ts, box in decode_req[t["track_key"]]:
                im = decoded.get(fi)
                if im is None:
                    tiles.append(np.zeros((200, 200, 3), dtype=np.uint8))
                else:
                    tiles.append(make_tile(im, box, scale, min_side, fi, ts))
            dst = STRIPS / f"{t['track_key']}.jpg"
            cv2.imwrite(str(dst), np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if dst.is_file():
                review_items.append({
                    "track_key": t["track_key"],
                    "view": t["view"],
                    "canonical_group": t["canonical_group"],
                    "first": t["first"],
                    "stop": t["stop"],
                    "source_name": t["source_name"],
                    "mapped_windows": len(track_to_wids[t["track_key"]]),
                })

    # Order: ALL aerial tracks FIRST, then surface tracks
    review_items.sort(key=lambda r: (0 if r["view"] == "aerial" else 1, r["canonical_group"], r["first"], r["track_key"]))

    with (OUT / "historical_windows.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in hist_rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    (OUT / "track_to_windows.json").write_text(
        json.dumps(track_to_wids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    build_review_html(review_items)

    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "r01_total": len(r01_raw),
        "strips_rendered": len(review_items),
        "strips_by_view": dict(Counter(r["view"] for r in review_items)),
        "mapped_windows_total": len(hist_rows),
        "mapped_windows_by_view": dict(Counter(r["view"] for r in hist_rows)),
        "unique_videos": len({r["sha256"] for r in hist_rows}),
        "unique_groups": len({r["canonical_group"] for r in hist_rows}),
        "tracks_with_windows": sum(1 for v in track_to_wids.values() if v),
        "stats": dict(stats),
        "review_html": "outputs/experiments/dual_v3/supervised_v4/review_r5/index.html",
        "holdout_overlap": 0,
        "blind": False,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
