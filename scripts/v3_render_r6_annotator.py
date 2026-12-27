"""Generate a self-contained HTML5 sparse keyframe-box annotator for the 13 user drowning videos.

Works directly over file:/// in Chrome/Edge with no backend server required.
Exports keyframes_r6.json (schema_version: "r6_keyframes_v1") for scripts/v3_build_r6_from_keyframes.py.
"""
from __future__ import annotations

import json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
ACQ = ROOT / "outputs/experiments/dual_v3/acquisition/user_drowning_20261224"
OUT_DIR = ROOT / "outputs/experiments/dual_v3/supervised_v4/annotate_r6_user"
OUT_HTML = OUT_DIR / "index.html"


def probe_videos(manifest: list[dict]) -> list[dict]:
    items = []
    for row in manifest:
        path = Path(row["path"])
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()
        if not (5.0 <= fps <= 120.0):
            fps = 30.0
        duration = round(nf / fps, 2) if fps > 0 else 0.0
        rel_src = f"../../acquisition/user_drowning_20261224/{path.name}"
        items.append({
            "stem": row["stem"],
            "sha256": row["sha256"],
            "source_group": row["source_group"],
            "title": row["original_name"],
            "src": rel_src,
            "width": w,
            "height": h,
            "fps": round(fps, 3),
            "frame_count": nf,
            "duration": duration,
        })
    items.sort(key=lambda x: x["stem"])
    return items


def render_html(videos: list[dict]) -> str:
    videos_json = json.dumps(videos, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>R6 真实溺水视频稀疏关键帧标注工具</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #0b1220;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --pos: #ef4444;
    --neg: #10b981;
    --res: #3b82f6;
    --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 12px 16px;
    background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
    font-size: 13px;
  }}
  .app {{ max-width: 1480px; margin: 0 auto; display: flex; flex-direction: column; gap: 10px; }}
  .guide {{
    background: #172554; border: 1px solid #1d4ed8; color: #dbeafe;
    padding: 8px 12px; border-radius: 8px; line-height: 1.5;
  }}
  .topbar {{
    display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
    background: var(--panel); padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
  }}
  select, input[type="range"], button {{
    font-family: inherit; font-size: 12px;
  }}
  select {{
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 8px; max-width: 520px;
  }}
  button {{
    border: 0; border-radius: 6px; padding: 6px 10px; cursor: pointer;
    font-weight: 600; color: #fff; background: #334155;
  }}
  button:hover {{ filter: brightness(1.12); }}
  .btn-pos {{ background: var(--pos); }}
  .btn-neg {{ background: var(--neg); }}
  .btn-res {{ background: var(--res); }}
  .btn-exp {{ background: var(--amber); color: #111827; margin-left: auto; }}
  .btn-rst {{ background: #7f1d1d; color: #fecaca; }}
  .btn-spd.active {{ background: #0284c7; }}
  .workspace {{
    display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 12px; align-items: start;
  }}
  .left-col {{ display: flex; flex-direction: column; gap: 8px; }}
  .stage-wrap {{
    position: relative; background: #020617; border: 1px solid var(--border);
    border-radius: 8px; min-height: 360px; max-height: 68vh;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
    user-select: none;
  }}
  video {{
    display: block; max-width: 100%; max-height: 68vh; width: auto; height: auto;
    pointer-events: none;
  }}
  canvas#overlay {{
    position: absolute; cursor: crosshair; touch-action: none;
  }}
  .transport {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px; display: flex; flex-direction: column; gap: 8px;
  }}
  .scrubber-row {{ display: flex; gap: 8px; align-items: center; }}
  .scrubber-row input[type="range"] {{ flex: 1; }}
  .timeline {{
    position: relative; height: 22px; background: var(--panel2);
    border: 1px solid var(--border); border-radius: 5px; overflow: hidden; cursor: pointer;
  }}
  .tl-span {{
    position: absolute; top: 3px; bottom: 3px; opacity: 0.35; border-radius: 3px; pointer-events: none;
  }}
  .tl-dot {{
    position: absolute; top: 50%; width: 9px; height: 9px; border-radius: 50%;
    transform: translate(-50%, -50%); border: 1px solid #fff; cursor: pointer;
  }}
  .tl-head {{
    position: absolute; top: 0; bottom: 0; width: 2px; background: #f8fafc; pointer-events: none;
  }}
  .ctrl-row {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .time-lbl {{ font-variant-numeric: tabular-nums; color: #e2e8f0; min-width: 120px; text-align: right; }}
  .sidebar {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; display: flex; flex-direction: column; gap: 10px;
    max-height: calc(68vh + 135px); overflow-y: auto;
  }}
  .sec-title {{ font-weight: 700; color: #e2e8f0; font-size: 13px; display: flex; justify-content: space-between; align-items: center; }}
  .add-row {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .add-row button {{ flex: 1; padding: 6px 6px; font-size: 11px; }}
  .track-list {{ display: flex; flex-direction: column; gap: 6px; }}
  .track-item {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 6px;
    padding: 7px 8px; cursor: pointer; display: flex; flex-direction: column; gap: 5px;
  }}
  .track-item.active {{ border-color: #f8fafc; box-shadow: 0 0 0 1px #f8fafc inset; }}
  .track-head {{ display: flex; gap: 6px; align-items: center; justify-content: space-between; }}
  .pill {{
    display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600;
  }}
  .pill-ok {{ background: #064e3b; color: #6ee7b7; }}
  .pill-warn {{ background: #451a03; color: #fcd34d; }}
  .kf-list {{ display: flex; flex-direction: column; gap: 4px; max-height: 220px; overflow-y: auto; }}
  .kf-item {{
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel2); border: 1px solid var(--border); border-radius: 4px; padding: 3px 6px;
  }}
  .kf-item button.seek {{ background: transparent; color: #e2e8f0; padding: 2px 4px; text-align: left; flex: 1; font-variant-numeric: tabular-nums; }}
  .kf-item button.del {{ background: #7f1d1d; color: #fecaca; padding: 1px 6px; font-size: 11px; }}
  .muted {{ color: var(--muted); font-size: 11px; }}
  .vid-title {{ color: #cbd5e1; font-size: 12px; line-height: 1.4; }}
  .hint {{ color: var(--muted); font-size: 11px; line-height: 1.5; }}
</style>
</head>
<body>
<div class="app">
  <div class="guide">
    <b>极简 3 步操作：</b>① 拖到真实溺水者出现的时间点，<b>直接鼠标拖拽画框</b>（若当前无轨迹会自动新建红色溺水轨迹）；
    ② 按 <b>D</b> 前进 0.5s（或 <b>E</b> 前进 0.1s）再拖一框，每 0.5~1s 标 1 个关键帧；
    ③ 按 <b>Space</b> 回放检查虚线插值框是否跟紧目标（偏了就暂停直接重画该帧）。全部完成后点右上角 <b>Export keyframes_r6.json</b>。
  </div>

  <div class="topbar">
    <select id="vidSelect"></select>
    <button id="btnPrevVid">&laquo; 上一段</button>
    <button id="btnNextVid">下一段 &raquo;</button>
    <button id="btnImport">导入 JSON</button>
    <input type="file" id="fileImport" accept="application/json" style="display:none">
    <button id="btnResetVid" class="btn-rst">清空当前视频</button>
    <button id="btnExport" class="btn-exp">Export keyframes_r6.json</button>
  </div>

  <div class="vid-title" id="vidMeta"></div>

  <div class="workspace">
    <div class="left-col">
      <div class="stage-wrap" id="stageWrap">
        <video id="video" muted playsinline preload="auto"></video>
        <canvas id="overlay"></canvas>
      </div>

      <div class="transport">
        <div class="scrubber-row">
          <input type="range" id="scrubber" min="0" max="1" step="0.05" value="0">
          <span class="time-lbl" id="timeLbl">0.00s / 0.00s</span>
        </div>
        <div class="timeline" id="timeline" title="点击跳转；圆点为当前轨迹关键帧"></div>
        <div class="ctrl-row">
          <button id="btnPlay">播放 / 暂停 (Space)</button>
          <button id="btnBm2">-2s</button>
          <button id="btnBm05">-0.5s (A)</button>
          <button id="btnBm01">-0.1s (Q)</button>
          <button id="btnBp01">+0.1s (E)</button>
          <button id="btnBp05">+0.5s (D)</button>
          <button id="btnBp2">+2s</button>
          <button id="btnPrevKf">&lt; 上一关键帧 (J)</button>
          <button id="btnNextKf">下一关键帧 (K) &gt;</button>
          <span class="muted" style="margin-left:auto">倍速:</span>
          <button class="btn-spd" data-spd="0.25">0.25x</button>
          <button class="btn-spd" data-spd="0.5">0.5x</button>
          <button class="btn-spd active" data-spd="1">1x</button>
          <button class="btn-spd" data-spd="2">2x</button>
        </div>
        <div class="hint">
          快捷键：<b>Space</b> 播放/暂停 | <b>A/D</b> 或 <b>←/→</b> ±0.5s | <b>Q/E</b> ±0.1s | <b>Shift+←/→</b> ±2s | <b>J/K</b> 上下关键帧 | <b>N</b> 新建溺水轨迹 | <b>Delete</b> 删除当前帧关键帧。<b>实线框</b>=关键帧，<b>虚线框</b>=线性插值预览。
        </div>
      </div>
    </div>

    <div class="sidebar">
      <div class="sec-title">
        <span>当前视频轨迹</span>
        <span class="muted" id="totalStats"></span>
      </div>
      <div class="add-row">
        <button class="btn-pos" id="addPos">+ 溺水正例</button>
        <button class="btn-neg" id="addNeg">+ 正常泳者</button>
        <button class="btn-res" id="addRes">+ 救援人员</button>
      </div>
      <div class="track-list" id="trackList"></div>
      <div class="sec-title">
        <span>当前轨迹关键帧</span>
        <span class="muted" id="activeTrackLbl">未选择</span>
      </div>
      <div class="kf-list" id="kfList"></div>
      <div class="muted" id="saveHint">所有标注自动保存至浏览器 localStorage</div>
    </div>
  </div>
</div>

<script>
const VIDEOS = {videos_json};
const STORE_KEY = 'dual_v3_r6_keyframes_v1';
const ROLE_COLOR = {{
  distress_pos: '#ef4444',
  normal_swim_neg: '#10b981',
  rescuer_neg: '#3b82f6',
}};
const ROLE_LABEL = {{
  distress_pos: '溺水',
  normal_swim_neg: '正常',
  rescuer_neg: '救援',
}};

let state = {{
  schema_version: 'r6_keyframes_v1',
  videos: {{}},
}};
try {{
  const saved = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');
  if (saved && saved.videos && typeof saved.videos === 'object') {{
    state = saved;
  }}
}} catch (e) {{}}

let vIdx = 0;
let activeTrackId = null;
let drag = null;

const vidEl = document.getElementById('video');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const stageWrap = document.getElementById('stageWrap');
const scrubber = document.getElementById('scrubber');
const timeline = document.getElementById('timeline');
const timeLbl = document.getElementById('timeLbl');
const vidSelect = document.getElementById('vidSelect');
const vidMeta = document.getElementById('vidMeta');
const trackList = document.getElementById('trackList');
const kfList = document.getElementById('kfList');
const activeTrackLbl = document.getElementById('activeTrackLbl');
const totalStats = document.getElementById('totalStats');

function curVideo() {{ return VIDEOS[vIdx]; }}

function ensureVidState(v) {{
  if (!state.videos[v.stem]) {{
    state.videos[v.stem] = {{ sha256: v.sha256, tracks: [] }};
  }}
  state.videos[v.stem].sha256 = v.sha256;
  return state.videos[v.stem];
}}

function save() {{
  try {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }} catch (e) {{}}
  updateSummaryUI();
}}

function nextTrackId(vs) {{
  let maxN = 0;
  for (const tr of vs.tracks) {{
    const m = /^T(\\d+)$/.exec(tr.id || '');
    if (m) maxN = Math.max(maxN, parseInt(m[1], 10));
  }}
  return 'T' + (maxN + 1);
}}

function addTrack(role) {{
  const vs = ensureVidState(curVideo());
  const tr = {{ id: nextTrackId(vs), role: role || 'distress_pos', keyframes: [] }};
  vs.tracks.push(tr);
  activeTrackId = tr.id;
  save();
  renderSidebar();
  renderTimeline();
  drawOverlay();
  return tr;
}}

function getActiveTrack() {{
  const vs = ensureVidState(curVideo());
  let tr = vs.tracks.find(x => x.id === activeTrackId);
  if (!tr && vs.tracks.length > 0) {{
    tr = vs.tracks[0];
    activeTrackId = tr.id;
  }}
  return tr || null;
}}

function clamp(v, lo, hi) {{ return Math.max(lo, Math.min(hi, v)); }}

function interpBox(tr, t) {{
  const kfs = tr.keyframes;
  if (!kfs || kfs.length === 0) return null;
  if (kfs.length === 1) {{
    if (Math.abs(t - kfs[0].t) <= 0.15) return {{ box: kfs[0].box, exact: true }};
    return null;
  }}
  const tMin = kfs[0].t;
  const tMax = kfs[kfs.length - 1].t;
  if (t < tMin - 0.08 || t > tMax + 0.08) return null;
  for (const kf of kfs) {{
    if (Math.abs(t - kf.t) <= 0.08) return {{ box: kf.box, exact: true }};
  }}
  for (let i = 0; i < kfs.length - 1; i++) {{
    const a = kfs[i], b = kfs[i + 1];
    if (t >= a.t && t <= b.t) {{
      const u = b.t > a.t ? (t - a.t) / (b.t - a.t) : 0;
      const box = [0, 1, 2, 3].map(j => a.box[j] + u * (b.box[j] - a.box[j]));
      return {{ box, exact: false }};
    }}
  }}
  return null;
}}

function syncCanvas() {{
  const wr = stageWrap.getBoundingClientRect();
  const vr = vidEl.getBoundingClientRect();
  if (vr.width < 10 || vr.height < 10) return;
  canvas.style.left = (vr.left - wr.left) + 'px';
  canvas.style.top = (vr.top - wr.top) + 'px';
  canvas.style.width = vr.width + 'px';
  canvas.style.height = vr.height + 'px';
  const dpr = window.devicePixelRatio || 1;
  const tw = Math.round(vr.width * dpr);
  const th = Math.round(vr.height * dpr);
  if (canvas.width !== tw || canvas.height !== th) {{
    canvas.width = tw;
    canvas.height = th;
  }}
  drawOverlay();
}}

function drawOverlay() {{
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.width / dpr;
  const h = canvas.height / dpr;
  if (w < 10 || h < 10) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const t = vidEl.currentTime || 0;
  const vs = ensureVidState(curVideo());
  for (const tr of vs.tracks) {{
    const res = interpBox(tr, t);
    if (!res) continue;
    const [x1, y1, x2, y2] = res.box;
    const px = x1 * w, py = y1 * h, pw = (x2 - x1) * w, ph = (y2 - y1) * h;
    const color = ROLE_COLOR[tr.role] || '#ef4444';
    const isAct = tr.id === activeTrackId;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = isAct ? 3 : 2;
    ctx.setLineDash(res.exact ? [] : [7, 5]);
    ctx.strokeRect(px, py, pw, ph);
    ctx.fillStyle = color + (res.exact ? '22' : '12');
    ctx.fillRect(px, py, pw, ph);
    const lbl = `${{tr.id}} ${{ROLE_LABEL[tr.role] || tr.role}}${{res.exact ? '' : ' ~'}}`;
    ctx.setLineDash([]);
    ctx.font = 'bold 12px system-ui, sans-serif';
    const tw = ctx.measureText(lbl).width + 8;
    const ly = py >= 18 ? py - 18 : py;
    ctx.fillStyle = color;
    ctx.fillRect(px, ly, tw, 17);
    ctx.fillStyle = '#fff';
    ctx.fillText(lbl, px + 4, ly + 13);
    ctx.restore();
  }}

  if (drag) {{
    const x1 = Math.min(drag.x0, drag.x1), y1 = Math.min(drag.y0, drag.y1);
    const bw = Math.abs(drag.x1 - drag.x0), bh = Math.abs(drag.y1 - drag.y0);
    const tr = getActiveTrack();
    const color = tr ? (ROLE_COLOR[tr.role] || '#ef4444') : '#ef4444';
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x1, y1, bw, bh);
    ctx.fillStyle = color + '33';
    ctx.fillRect(x1, y1, bw, bh);
    ctx.restore();
  }}
}}

function canvasPoint(e) {{
  const r = canvas.getBoundingClientRect();
  return {{
    x: clamp(e.clientX - r.left, 0, r.width),
    y: clamp(e.clientY - r.top, 0, r.height),
    w: r.width,
    h: r.height,
  }};
}}

canvas.addEventListener('mousedown', e => {{
  if (e.button !== 0) return;
  if (!vidEl.paused) vidEl.pause();
  const pt = canvasPoint(e);
  drag = {{ x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y, w: pt.w, h: pt.h }};
  drawOverlay();
}});

window.addEventListener('mousemove', e => {{
  if (!drag) return;
  const pt = canvasPoint(e);
  drag.x1 = pt.x;
  drag.y1 = pt.y;
  drag.w = pt.w;
  drag.h = pt.h;
  drawOverlay();
}});

window.addEventListener('mouseup', () => {{
  if (!drag) return;
  const d = drag;
  drag = null;
  const bw = Math.abs(d.x1 - d.x0);
  const bh = Math.abs(d.y1 - d.y0);
  if (bw < 8 || bh < 8 || d.w < 10 || d.h < 10) {{
    drawOverlay();
    return;
  }}
  let tr = getActiveTrack();
  if (!tr) tr = addTrack('distress_pos');
  const box = [
    Number((Math.min(d.x0, d.x1) / d.w).toFixed(5)),
    Number((Math.min(d.y0, d.y1) / d.h).toFixed(5)),
    Number((Math.max(d.x0, d.x1) / d.w).toFixed(5)),
    Number((Math.max(d.y0, d.y1) / d.h).toFixed(5)),
  ];
  const t = Number((vidEl.currentTime || 0).toFixed(3));
  const nearIdx = tr.keyframes.findIndex(k => Math.abs(k.t - t) <= 0.15);
  if (nearIdx >= 0) {{
    tr.keyframes[nearIdx] = {{ t, box }};
  }} else {{
    tr.keyframes.push({{ t, box }});
  }}
  tr.keyframes.sort((a, b) => a.t - b.t);
  save();
  renderSidebar();
  renderTimeline();
  drawOverlay();
}});

function seekTo(sec) {{
  const dur = isFinite(vidEl.duration) && vidEl.duration > 0 ? vidEl.duration : curVideo().duration;
  vidEl.currentTime = clamp(sec, 0, dur || 0);
  updateTimeUI();
}}

function step(delta) {{
  if (!vidEl.paused) vidEl.pause();
  seekTo((vidEl.currentTime || 0) + delta);
}}

function deleteNearestKf() {{
  const tr = getActiveTrack();
  if (!tr || !tr.keyframes.length) return;
  const t = vidEl.currentTime || 0;
  let best = -1, bestD = 0.2;
  tr.keyframes.forEach((k, i) => {{
    const d = Math.abs(k.t - t);
    if (d <= bestD) {{ bestD = d; best = i; }}
  }});
  if (best >= 0) {{
    tr.keyframes.splice(best, 1);
    save();
    renderSidebar();
    renderTimeline();
    drawOverlay();
  }}
}}

function jumpKf(dir) {{
  const tr = getActiveTrack();
  if (!tr || !tr.keyframes.length) return;
  const t = vidEl.currentTime || 0;
  if (dir > 0) {{
    const nxt = tr.keyframes.find(k => k.t > t + 0.05);
    if (nxt) seekTo(nxt.t);
  }} else {{
    for (let i = tr.keyframes.length - 1; i >= 0; i--) {{
      if (tr.keyframes[i].t < t - 0.05) {{ seekTo(tr.keyframes[i].t); break; }}
    }}
  }}
}}

function updateTimeUI() {{
  const dur = isFinite(vidEl.duration) && vidEl.duration > 0 ? vidEl.duration : curVideo().duration;
  const t = vidEl.currentTime || 0;
  scrubber.max = dur || 1;
  scrubber.value = t;
  timeLbl.textContent = `${{t.toFixed(2)}}s / ${{(dur || 0).toFixed(2)}}s`;
  renderTimeline();
}}

function renderTimeline() {{
  const dur = (isFinite(vidEl.duration) && vidEl.duration > 0 ? vidEl.duration : curVideo().duration) || 1;
  const t = vidEl.currentTime || 0;
  timeline.innerHTML = '';
  const vs = ensureVidState(curVideo());
  for (const tr of vs.tracks) {{
    if (tr.keyframes.length >= 2) {{
      const s = document.createElement('div');
      s.className = 'tl-span';
      const t0 = tr.keyframes[0].t, t1 = tr.keyframes[tr.keyframes.length - 1].t;
      s.style.left = (t0 / dur * 100) + '%';
      s.style.width = Math.max(0.5, (t1 - t0) / dur * 100) + '%';
      s.style.background = ROLE_COLOR[tr.role] || '#ef4444';
      timeline.appendChild(s);
    }}
  }}
  const act = getActiveTrack();
  if (act) {{
    for (const kf of act.keyframes) {{
      const dot = document.createElement('div');
      dot.className = 'tl-dot';
      dot.style.left = (kf.t / dur * 100) + '%';
      dot.style.background = ROLE_COLOR[act.role] || '#ef4444';
      dot.title = `${{act.id}} @ ${{kf.t.toFixed(2)}}s`;
      dot.addEventListener('click', ev => {{ ev.stopPropagation(); seekTo(kf.t); }});
      timeline.appendChild(dot);
    }}
  }}
  const head = document.createElement('div');
  head.className = 'tl-head';
  head.style.left = (clamp(t / dur, 0, 1) * 100) + '%';
  timeline.appendChild(head);
}}

timeline.addEventListener('click', e => {{
  const r = timeline.getBoundingClientRect();
  const dur = (isFinite(vidEl.duration) && vidEl.duration > 0 ? vidEl.duration : curVideo().duration) || 1;
  seekTo(clamp((e.clientX - r.left) / r.width, 0, 1) * dur);
}});

function updateSummaryUI() {{
  vidSelect.innerHTML = '';
  let totTracks = 0, totKfs = 0, doneVids = 0;
  VIDEOS.forEach((v, i) => {{
    const vs = state.videos[v.stem];
    const nTr = vs ? vs.tracks.length : 0;
    const nKf = vs ? vs.tracks.reduce((a, tr) => a + tr.keyframes.length, 0) : 0;
    totTracks += nTr;
    totKfs += nKf;
    if (nKf > 0) doneVids++;
    const opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = `${{v.stem}} [${{nTr}}轨/${{nKf}}帧] (${{v.duration}}s) - ${{v.title}}`;
    if (i === vIdx) opt.selected = true;
    vidSelect.appendChild(opt);
  }});
  totalStats.textContent = `共 ${{doneVids}}/${{VIDEOS.length}} 段 | ${{totTracks}} 轨 | ${{totKfs}} 关键帧`;
}}

function renderSidebar() {{
  const vs = ensureVidState(curVideo());
  const act = getActiveTrack();
  trackList.innerHTML = '';
  if (vs.tracks.length === 0) {{
    trackList.innerHTML = '<div class="muted">暂无轨迹。直接拖拽视频画面画框，或点击上方按钮新建。</div>';
  }}
  vs.tracks.forEach(tr => {{
    const item = document.createElement('div');
    item.className = 'track-item' + (act && tr.id === act.id ? ' active' : '');
    item.addEventListener('click', () => {{
      activeTrackId = tr.id;
      renderSidebar();
      renderTimeline();
      drawOverlay();
    }});
    const head = document.createElement('div');
    head.className = 'track-head';
    const left = document.createElement('div');
    left.innerHTML = `<span class="pill" style="background:${{ROLE_COLOR[tr.role] || '#ef4444'}}">${{tr.id}}</span>`;
    const sel = document.createElement('select');
    sel.addEventListener('click', e => e.stopPropagation());
    [['distress_pos', '溺水正例 (distress_pos)'], ['normal_swim_neg', '正常泳者 (normal_swim_neg)'], ['rescuer_neg', '救援人员 (rescuer_neg)']].forEach(([val, txt]) => {{
      const o = document.createElement('option');
      o.value = val; o.textContent = txt;
      if (tr.role === val) o.selected = true;
      sel.appendChild(o);
    }});
    sel.addEventListener('change', () => {{
      tr.role = sel.value;
      save(); renderSidebar(); renderTimeline(); drawOverlay();
    }});
    const delBtn = document.createElement('button');
    delBtn.className = 'btn-rst';
    delBtn.style.padding = '2px 6px';
    delBtn.textContent = '删轨';
    delBtn.addEventListener('click', e => {{
      e.stopPropagation();
      vs.tracks = vs.tracks.filter(x => x.id !== tr.id);
      if (activeTrackId === tr.id) activeTrackId = vs.tracks.length ? vs.tracks[0].id : null;
      save(); renderSidebar(); renderTimeline(); drawOverlay();
    }});
    head.appendChild(left);
    head.appendChild(sel);
    head.appendChild(delBtn);

    const kfs = tr.keyframes;
    const span = kfs.length ? (kfs[kfs.length - 1].t - kfs[0].t) : 0;
    const okTcn = kfs.length >= 2 && span >= 1.5;
    const meta = document.createElement('div');
    meta.style.display = 'flex';
    meta.style.justifyContent = 'space-between';
    meta.style.alignItems = 'center';
    const rangeTxt = kfs.length ? `${{kfs[0].t.toFixed(1)}}..${{kfs[kfs.length - 1].t.toFixed(1)}}s (${{kfs.length}}帧)` : '0 帧';
    meta.innerHTML = `<span class="muted">${{rangeTxt}}</span><span class="pill ${{okTcn ? 'pill-ok' : 'pill-warn'}}">${{okTcn ? '✅ 可生成TCN+YOLO' : '仅YOLO检测框'}}</span>`;

    item.appendChild(head);
    item.appendChild(meta);
    trackList.appendChild(item);
  }});

  kfList.innerHTML = '';
  if (!act) {{
    activeTrackLbl.textContent = '未选择';
    return;
  }}
  activeTrackLbl.textContent = `${{act.id}} (${{act.keyframes.length}}帧)`;
  act.keyframes.forEach((kf, i) => {{
    const row = document.createElement('div');
    row.className = 'kf-item';
    const sbtn = document.createElement('button');
    sbtn.className = 'seek';
    sbtn.textContent = `t=${{kf.t.toFixed(2)}}s  [${{kf.box.map(v => v.toFixed(2)).join(', ')}}]`;
    sbtn.addEventListener('click', () => seekTo(kf.t));
    const dbtn = document.createElement('button');
    dbtn.className = 'del';
    dbtn.textContent = '×';
    dbtn.addEventListener('click', () => {{
      act.keyframes.splice(i, 1);
      save(); renderSidebar(); renderTimeline(); drawOverlay();
    }});
    row.appendChild(sbtn);
    row.appendChild(dbtn);
    kfList.appendChild(row);
  }});
}}

function loadVideo(i) {{
  vIdx = clamp(i, 0, VIDEOS.length - 1);
  const v = curVideo();
  const vs = ensureVidState(v);
  activeTrackId = vs.tracks.length ? vs.tracks[0].id : null;
  vidEl.src = v.src;
  vidEl.load();
  vidMeta.innerHTML = `<b>${{v.stem}}</b> | 分辨率: ${{v.width}}×${{v.height}} | ${{v.fps}} fps | 时长: ${{v.duration}}s | 原文件: ${{v.title}}`;
  updateSummaryUI();
  renderSidebar();
  renderTimeline();
}}

vidEl.addEventListener('loadedmetadata', () => {{ syncCanvas(); updateTimeUI(); }});
vidEl.addEventListener('seeked', () => {{ updateTimeUI(); drawOverlay(); }});
vidEl.addEventListener('timeupdate', () => {{ updateTimeUI(); drawOverlay(); }});
window.addEventListener('resize', syncCanvas);
if (typeof ResizeObserver !== 'undefined') {{
  new ResizeObserver(syncCanvas).observe(stageWrap);
}}

function rafLoop() {{
  if (!vidEl.paused && !vidEl.ended) {{
    updateTimeUI();
    drawOverlay();
  }}
  requestAnimationFrame(rafLoop);
}}
requestAnimationFrame(rafLoop);

vidSelect.addEventListener('change', () => loadVideo(parseInt(vidSelect.value, 10)));
document.getElementById('btnPrevVid').addEventListener('click', () => loadVideo(vIdx - 1));
document.getElementById('btnNextVid').addEventListener('click', () => loadVideo(vIdx + 1));
document.getElementById('btnPlay').addEventListener('click', () => {{
  if (vidEl.paused) vidEl.play().catch(() => {{}}); else vidEl.pause();
}});
document.getElementById('btnBm2').addEventListener('click', () => step(-2));
document.getElementById('btnBm05').addEventListener('click', () => step(-0.5));
document.getElementById('btnBm01').addEventListener('click', () => step(-0.1));
document.getElementById('btnBp01').addEventListener('click', () => step(0.1));
document.getElementById('btnBp05').addEventListener('click', () => step(0.5));
document.getElementById('btnBp2').addEventListener('click', () => step(2));
document.getElementById('btnPrevKf').addEventListener('click', () => jumpKf(-1));
document.getElementById('btnNextKf').addEventListener('click', () => jumpKf(1));
scrubber.addEventListener('input', () => {{
  if (!vidEl.paused) vidEl.pause();
  seekTo(parseFloat(scrubber.value));
}});
document.querySelectorAll('.btn-spd').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.btn-spd').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    vidEl.playbackRate = parseFloat(btn.dataset.spd);
  }});
}});

document.getElementById('addPos').addEventListener('click', () => addTrack('distress_pos'));
document.getElementById('addNeg').addEventListener('click', () => addTrack('normal_swim_neg'));
document.getElementById('addRes').addEventListener('click', () => addTrack('rescuer_neg'));

document.getElementById('btnResetVid').addEventListener('click', () => {{
  const v = curVideo();
  if (!confirm(`确认清空 ${{v.stem}} 的全部轨迹与关键帧？`)) return;
  state.videos[v.stem] = {{ sha256: v.sha256, tracks: [] }};
  activeTrackId = null;
  save(); renderSidebar(); renderTimeline(); drawOverlay();
}});

document.getElementById('btnExport').addEventListener('click', () => {{
  const payload = {{
    schema_version: 'r6_keyframes_v1',
    exported_at: new Date().toISOString(),
    videos: state.videos,
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'keyframes_r6.json';
  a.click();
}});

const fileImport = document.getElementById('fileImport');
document.getElementById('btnImport').addEventListener('click', () => fileImport.click());
fileImport.addEventListener('change', () => {{
  const f = fileImport.files && fileImport.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {{
    try {{
      const data = JSON.parse(String(rd.result || ''));
      if (!data.videos || typeof data.videos !== 'object') throw new Error('missing videos');
      state = {{ schema_version: 'r6_keyframes_v1', videos: data.videos }};
      save();
      loadVideo(vIdx);
    }} catch (err) {{
      alert('导入失败: ' + err.message);
    }}
  }};
  rd.readAsText(f);
  fileImport.value = '';
}});

document.addEventListener('keydown', e => {{
  const tag = e.target && e.target.tagName;
  if (tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA') return;
  if (e.code === 'Space') {{
    e.preventDefault();
    if (vidEl.paused) vidEl.play().catch(() => {{}}); else vidEl.pause();
  }} else if (e.key === 'a' || e.key === 'A') {{
    step(-0.5);
  }} else if (e.key === 'd' || e.key === 'D') {{
    step(0.5);
  }} else if (e.key === 'q' || e.key === 'Q') {{
    step(-0.1);
  }} else if (e.key === 'e' || e.key === 'E') {{
    step(0.1);
  }} else if (e.key === 'ArrowLeft') {{
    e.preventDefault();
    step(e.shiftKey ? -2.0 : -0.5);
  }} else if (e.key === 'ArrowRight') {{
    e.preventDefault();
    step(e.shiftKey ? 2.0 : 0.5);
  }} else if (e.key === 'j' || e.key === 'J') {{
    jumpKf(-1);
  }} else if (e.key === 'k' || e.key === 'K') {{
    jumpKf(1);
  }} else if (e.key === 'n' || e.key === 'N') {{
    addTrack('distress_pos');
  }} else if (e.key === 'Delete' || e.key === 'Backspace') {{
    e.preventDefault();
    deleteNearestKf();
  }}
}});

loadVideo(0);
</script>
</body>
</html>
"""


def main() -> None:
    manifest = json.loads((ACQ / "manifest.json").read_text(encoding="utf-8"))
    videos = probe_videos(manifest)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(render_html(videos), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_HTML} ({len(videos)} videos)")


if __name__ == "__main__":
    main()
