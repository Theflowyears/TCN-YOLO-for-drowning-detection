"""Generate neutral interactive keyboard-triage HTML for Round 6 user drowning videos."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"

rows = [
    json.loads(l)
    for l in (SUP / "round6_user/user_windows.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]
items = [
    {
        "window_id": r["window_id"],
        "stem": r["stem"],
        "view": r["view"],
        "canonical_group": r["canonical_group"],
        "frames": r["frames"],
        "t_start": r.get("t_start", 0.0),
        "t_end": r.get("t_end", 0.0),
        "title": r["title"],
    }
    for r in rows
]
# Chronological order grouped by video stem (ud_01..ud_13)
items.sort(key=lambda r: (r["stem"], r["t_start"], r["window_id"]))
data_json = json.dumps(items, ensure_ascii=False)
html = f"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>V3 Round 6 用户新溺水视频人工快审 (v2 全景+高召回)</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #111827; color: #f3f4f6; margin: 20px; }}
  .card {{ max-width: 1060px; margin: 0 auto; background: #1f2937; padding: 18px; border-radius: 10px; }}
  .topbar {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }}
  select {{ background: #374151; color: #f3f4f6; border: 1px solid #4b5563; border-radius: 6px; padding: 6px 10px; max-width: 520px; }}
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
  <div class="topbar">
    <select id="vidJump" onchange="jumpVideo(this.value)"></select>
    <button class="nav" onclick="nextVideo()">Next Video &raquo;</button>
  </div>
  <div id="hdr"></div>
  <img id="img" src="" alt="contact strip">
  <div class="meta" id="meta"></div>
  <div class="tally" id="tally"></div>
  <div class="btns">
    <button class="b1" onclick="decide('distress_pos')">[1] 溺水/遇险正例 (distress_pos)</button>
    <button class="b2" onclick="decide('normal_swim_neg')">[2] 正常游泳 (normal_swim_neg)</button>
    <button class="b3" onclick="decide('rescuer_neg')">[3] 救援人员 (rescuer_neg)</button>
    <button class="b4" onclick="decide('reject')">[4] 剔除/岸边/不清晰 (reject)</button>
  </div>
  <div class="btns">
    <button class="nav" onclick="step(-1)">&larr; Prev</button>
    <button class="nav" onclick="step(1)">Next &rarr;</button>
    <button class="rst" onclick="resetAll()">清空进度</button>
    <button class="exp" onclick="exportJson()">Export decisions_r6.json</button>
  </div>
</div>
<script>
const ITEMS = {data_json};
const STORE_KEY = 'dual_v3_decisions_r6_v2';
let decisions = {{}};
try {{ decisions = JSON.parse(localStorage.getItem(STORE_KEY) || '{{}}') || {{}}; }} catch (e) {{ decisions = {{}}; }}
let idx = 0;
const VIDEOS = [];
const VID_FIRST = {{}};
for (let i = 0; i < ITEMS.length; i++) {{
  const s = ITEMS[i].stem;
  if (VID_FIRST[s] === undefined) {{
    VID_FIRST[s] = i;
    VIDEOS.push({{stem: s, title: ITEMS[i].title}});
  }}
}}
function save() {{ try {{ localStorage.setItem(STORE_KEY, JSON.stringify(decisions)); }} catch (e) {{}} }}
function updateDropdown() {{
  const sel = document.getElementById('vidJump');
  const curStem = ITEMS.length ? ITEMS[idx].stem : '';
  sel.innerHTML = '';
  for (const v of VIDEOS) {{
    const subset = ITEMS.filter(x => x.stem === v.stem);
    const done = subset.filter(x => decisions[x.window_id]).length;
    const opt = document.createElement('option');
    opt.value = v.stem;
    opt.textContent = `${{v.stem}} (${{done}}/${{subset.length}}) - ${{v.title}}`;
    if (v.stem === curStem) opt.selected = true;
    sel.appendChild(opt);
  }}
}}
function jumpVideo(stem) {{
  if (VID_FIRST[stem] !== undefined) {{ idx = VID_FIRST[stem]; render(); }}
}}
function nextVideo() {{
  if (!ITEMS.length) return;
  const curStem = ITEMS[idx].stem;
  const pos = VIDEOS.findIndex(v => v.stem === curStem);
  if (pos >= 0 && pos + 1 < VIDEOS.length) {{
    jumpVideo(VIDEOS[pos + 1].stem);
  }}
}}
function updateTally() {{
  const c = {{distress_pos:0, normal_swim_neg:0, rescuer_neg:0, reject:0}};
  for (const it of ITEMS) {{
    const d = decisions[it.window_id];
    if (d && c[d] !== undefined) c[d]++;
  }}
  const done = c.distress_pos + c.normal_swim_neg + c.rescuer_neg + c.reject;
  document.getElementById('tally').textContent =
    `已完成 ${{done}}/${{ITEMS.length}} | 正例:${{c.distress_pos}} 正常:${{c.normal_swim_neg}} 救援:${{c.rescuer_neg}} 剔除:${{c.reject}} 待审:${{ITEMS.length-done}}（自动保存至浏览器 localStorage）`;
}}
function render() {{
  if (!ITEMS.length) {{ document.getElementById('hdr').textContent = 'No strips'; return; }}
  const it = ITEMS[idx];
  const d = decisions[it.window_id] || 'undecided';
  const vcls = it.view === 'aerial' ? 'badge aerial' : 'badge';
  document.getElementById('hdr').innerHTML =
    `<span class="badge">R6 v2: ${{idx+1}} / ${{ITEMS.length}}</span>` +
    `<span class="${{vcls}}">${{it.view}}</span>` +
    `<span class="badge">${{it.canonical_group}}</span>` +
    `<span class="badge">t=${{Number(it.t_start).toFixed(1)}}..${{Number(it.t_end).toFixed(1)}}s</span>` +
    `<span class="badge">decision: ${{d}}</span>`;
  document.getElementById('img').src = 'strips/' + it.window_id + '.jpg';
  document.getElementById('meta').innerHTML =
    `<b>${{it.window_id}}</b> | 时间: <b>${{Number(it.t_start).toFixed(1)}}s ~ ${{Number(it.t_end).toFixed(1)}}s</b> | frames: ${{it.frames[0]}}..${{it.frames[15]}}<br>` +
    `原视频: ${{it.title}}`;
  updateDropdown();
  updateTally();
}}
function decide(v) {{ decisions[ITEMS[idx].window_id] = v; save(); if (idx < ITEMS.length - 1) idx++; render(); }}
function step(d) {{ idx = Math.max(0, Math.min(ITEMS.length - 1, idx + d)); render(); }}
function resetAll() {{ if (confirm('确认清空 R6 v2 全部复核进度？')) {{ decisions = {{}}; save(); idx = 0; render(); }} }}
function exportJson() {{
  const blob = new Blob([JSON.stringify({{decisions}}, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'decisions_r6.json'; a.click();
}}
document.addEventListener('keydown', e => {{
  if (e.target && e.target.tagName === 'SELECT') return;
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
out = SUP / "review_r6_user/index.html"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(html, encoding="utf-8", newline="\n")
print(f"Wrote {out} ({len(items)} neutral items)")
