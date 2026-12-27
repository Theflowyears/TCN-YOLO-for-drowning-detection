"use strict";
(function () {
  const session = buildDemoSession();
  const W = session.width, H = session.height;
  const canvas = document.getElementById("scene");
  const ctx = canvas.getContext("2d");
  const $ = (id) => document.getElementById(id);

  // T2：类别与配色由数据驱动，不假设类别数量（person_agnostic 会话 nc=1 也不会退化）
  const palette = ["#38bdf8", "#f87171", "#fbbf24", "#a78bfa", "#34d399", "#f472b6"];
  const classColor = (i) => palette[i % palette.length];
  const classNames = session.class_names;

  const cfg = {
    mode: "yolo_tcn_fusion", w: 0.6, alertThreshold: 0.65,
    minCredit: 5, decay: 0.5, minLength: 4, cooldown: 8,
    resetBelow: 0.4, contract: "capped", tcnEnabled: true,
    showBoxes: true, showTracks: true, showAlerts: true,
  };

  let frame = 0, playing = false, acc = 0, lastTs = 0;
  let machines = new Map(), stats = new Map(), alertEvents = [];

  // TCN 真值三态：数据不产出概率（tcn_enabled=false）/ 产出不参与门控（yolo_only）/ 参与门控
  const tcnTruth = () => cfg.tcnEnabled
    ? (cfg.mode === "yolo_only" ? "loaded-not-scoring" : "scoring")
    : "off";

  function resetRun() {
    machines = new Map(); stats = new Map(); alertEvents = [];
    const rb = Math.min(cfg.resetBelow, Math.max(0, cfg.alertThreshold - 0.01));
    for (const t of session.tracks) {
      machines.set(t.id, PIPELINE_MIRROR.makeCreditMachine({
        alertThreshold: cfg.alertThreshold, minCredit: cfg.minCredit,
        decayPerFrame: cfg.decay, minLength: cfg.minLength,
        cooldownFrames: Math.max(1, Math.round(cfg.cooldown * session.fps)),
        resetBelow: rb, contract: cfg.contract,
      }));
      stats.set(t.id, { seen: 0, lastSeen: -1, gaps: 0, pts: [], credit: 0,
        state: "none", score: 0, emits: 0, cls: null, pending: false, above: false });
    }
    renderStatic();
  }

  function advance() {
    const dets = session.detections[frame] || [];
    const tcnMap = cfg.tcnEnabled ? (session.tcn_probability[frame] || {}) : {};
    const present = new Set(dets.map((d) => d.track_id));

    for (const t of session.tracks) {
      const s = stats.get(t.id);
      if (present.has(t.id)) {
        if (s.lastSeen >= 0 && frame - s.lastSeen > 1) s.gaps += frame - s.lastSeen - 1;
        s.lastSeen = frame; s.seen += 1;
      }
    }

    for (const d of dets) {
      const s = stats.get(d.track_id);
      const tcnProb = Object.prototype.hasOwnProperty.call(tcnMap, d.track_id) ? tcnMap[d.track_id] : null;
      const r = PIPELINE_MIRROR.fuse({ mode: cfg.mode, w: cfg.w, yoloConf: d.yolo_confidence, tcnProb });
      const m = machines.get(d.track_id);
      // §6.2.1：缺时序证据的帧不进积分器（credit 不累积、结构上不可能发射）。
      const emitted = r.evidence === "none" ? false : m.update(frame, s.seen, r.score);
      s.credit = m.credit; s.score = r.score; s.cls = d.cls; s.pending = m.pending;
      s.above = r.score >= cfg.alertThreshold;
      // T4 / I2 三态：无时序证据 ≠ 时序证据低 ≠ 达阈值。绝不把「无证据」画成全绿安全态。
      s.state = tcnProb == null ? "none" : (tcnProb >= cfg.alertThreshold ? "high" : "low");
      s.pts.push([d.bbox[0] + d.bbox[2] / 2, d.bbox[1] + d.bbox[3] / 2]);
      if (s.pts.length > 240) s.pts.shift();
      if (emitted) {
        s.emits += 1;
        alertEvents.push({ frame, track: d.track_id, score: r.score, evidence: r.evidence,
          credit: m.lastEmitCredit, fallback: r.evidence === "detector-only" });
        if (alertEvents.length > 200) alertEvents.shift();
      }
    }

    draw(dets);
    updatePanels();
    frame += 1;
    if (frame >= session.frames) { frame = 0; resetRun(); }
  }

  function draw(dets) {
    const g = ctx.createLinearGradient(0, 110, 0, H);
    g.addColorStop(0, "#0e4a6e"); g.addColorStop(1, "#0a2e46");
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#9b8f7d"; ctx.fillRect(0, 0, W, 110);          // 池岸
    ctx.fillStyle = "rgba(0,0,0,.25)"; ctx.fillRect(0, 104, W, 6);
    ctx.strokeStyle = "rgba(255,255,255,.14)"; ctx.lineWidth = 2; ctx.setLineDash([12, 16]);
    for (let i = 1; i <= 4; i++) { ctx.beginPath(); ctx.moveTo(0, 130 + i * 80); ctx.lineTo(W, 130 + i * 80); ctx.stroke(); }
    ctx.setLineDash([]);

    for (const d of dets) { // 人物 + 涟漪；I2 三态：无证据者整体弱化
      const [x, y, w, h] = d.bbox, cx = x + w / 2, cy = y + h / 2;
      const s = stats.get(d.track_id);
      const weak = s && s.state === "none" && !s.above;  // 暖机/无时序证据：视觉权重必须低
      ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.ellipse(cx, cy + h * 0.4, w * 0.9, h * 0.3, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = classColor(d.cls);
      ctx.globalAlpha = weak ? 0.4 : 0.85;
      ctx.beginPath(); ctx.ellipse(cx, cy, w / 2, h / 2, 0, 0, Math.PI * 2); ctx.fill();
      ctx.globalAlpha = 1;
    }

    if (cfg.showTracks) {
      for (const [, s] of stats) {
        if (s.pts.length < 2) continue;
        for (let i = 1; i < s.pts.length; i++) {
          // I2 三态线型：none=灰虚线细 / low=类别色细 / high 或达阈值=粗
          ctx.strokeStyle = s.state === "none" ? "#64748b" : (s.above ? "#ef4444" : classColor(s.cls ?? 0));
          ctx.lineWidth = s.state === "none" ? 1 : (s.above ? 2.5 : 1.5);
          if (s.state === "none") ctx.setLineDash([4, 6]); else ctx.setLineDash([]);
          ctx.globalAlpha = (i / s.pts.length) * (s.state === "none" ? 0.3 : 0.5);
          ctx.beginPath(); ctx.moveTo(s.pts[i - 1][0], s.pts[i - 1][1]); ctx.lineTo(s.pts[i][0], s.pts[i][1]); ctx.stroke();
        }
        ctx.globalAlpha = 1; ctx.setLineDash([]);
      }
    }

    if (cfg.showBoxes) {
      ctx.font = "12px Consolas, monospace";
      for (const d of dets) {
        const [x, y, w, h] = d.bbox;
        const s = stats.get(d.track_id);
        const hot = cfg.showAlerts && s && (s.credit >= cfg.minCredit || s.pending);
        if (s && s.state === "none" && !hot) {         // 态1：无时序证据 —— 灰虚线细框
          ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
        } else if (hot) {                               // 态3：达阈值 pending/fired —— 红粗实线
          ctx.strokeStyle = "#ef4444"; ctx.lineWidth = 3; ctx.setLineDash([]);
        } else {                                        // 态2：有时序证据、低于阈值 —— 类别色实线
          ctx.strokeStyle = classColor(d.cls); ctx.lineWidth = 2; ctx.setLineDash([]);
        }
        ctx.strokeRect(x, y, w, h);
        ctx.setLineDash([]);
        const suffix = hot ? " !credit>=min" : (s && s.state === "none" ? " 无时序证据" : "");
        const label = `T${d.track_id} ${classNames[d.cls] ?? "cls" + d.cls} ${d.yolo_confidence.toFixed(2)}${suffix}`;
        drawLabel(label, x, y, w, hot, s && s.state === "none" && !hot);
      }
    }

    if (cfg.showAlerts) { // 本帧发射的告警画扩散环；I5：兜底来源弱化为琥珀虚环
      for (const ev of alertEvents) {
        if (ev.frame !== frame) continue;
        const d = dets.find((dd) => dd.track_id === ev.track);
        if (!d) continue;
        const cx = d.bbox[0] + d.bbox[2] / 2, cy = d.bbox[1] + d.bbox[3] / 2;
        if (ev.fallback) {
          ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2; ctx.setLineDash([6, 6]);
        } else {
          ctx.strokeStyle = "#ef4444"; ctx.lineWidth = 3; ctx.setLineDash([]);
        }
        ctx.beginPath(); ctx.arc(cx, cy, 40, 0, Math.PI * 2); ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  // I6：标签锚定在框左上，贴近画布右缘/上缘时翻转或钳制，不溢出裁剪
  function drawLabel(label, x, y, w, hot, weak) {
    const tw = ctx.measureText(label).width + 10;
    let bx = x;
    if (bx + tw > W) bx = x + w - tw;                   // 翻转到框右缘对齐
    bx = Math.max(2, Math.min(bx, W - tw - 2));         // 最终钳制在画布内
    let by = y - 17;
    if (by < 0) by = y + 1;                             // 贴顶则画入框内上沿
    ctx.fillStyle = "rgba(0,0,0,.55)"; ctx.fillRect(bx, by, tw, 15);
    ctx.fillStyle = weak ? "#cbd5e1" : (hot ? "#fecaca" : "#fff");
    ctx.fillText(label, bx + 5, by + 11);
  }

  const contractBlurb = () => cfg.contract === "legacy"
    ? "credit 条量程：旧 shipped 行为（未封顶 consecutive += 1）仅作对照；正式后端 Task 12 起为封顶+硬清零+发射归零。"
    : "credit 条量程：I2 裁定契约 · 恒为 0…min_credit（命中封顶、reset_below 硬清零、死区衰减、发射归零）。";

  let lastPanelFrame = -1;
  function updatePanels() {
    $("frame-label").textContent = `frame ${frame} / ${session.frames}`;
    if (lastPanelFrame >= 0 && frame - lastPanelFrame < 3) return; // 粗节流；性能优化归 F2.4
    lastPanelFrame = frame;
    const rows = [];
    for (const t of session.tracks) {
      const s = stats.get(t.id);
      if (!s || s.seen === 0) continue;
      const stateTxt = s.state === "none" ? "无时序证据" : s.state === "low" ? "时序证据低" : "时序证据高";
      const clsTxt = s.cls == null ? "—" : (classNames[s.cls] ?? ("cls" + s.cls));
      const capped = cfg.contract !== "legacy";
      const denom = capped ? cfg.minCredit : Math.max(cfg.minCredit, s.credit);
      const pct = Math.max(0, Math.min(100, (s.credit / Math.max(denom, 1e-6)) * 100)).toFixed(1);
      const pend = capped && s.credit >= cfg.minCredit;
      const barTxt = capped
        ? `credit ${s.credit.toFixed(2)} / ${cfg.minCredit.toFixed(1)}（量程 0…min_credit${pend ? " · 已达上限·待冷却" : ""}）`
        : `credit ${s.credit.toFixed(2)}（未封顶·shipped）`;
      rows.push(`<div class="row st-${s.state}${s.above ? " above" : ""}${pend ? " pend" : ""}">
        <div class="head"><b>T${t.id} ${t.name}</b><span class="tag ${s.state}">${stateTxt}</span></div>
        <div class="sub">类别 <b style="color:${classColor(s.cls ?? 0)}">${clsTxt}</b> ·
          出现 ${s.seen}f · 缺席 ${s.gaps}f · 告警 ${s.emits} 次${s.above ? " · <b class='warn'>score≥阈值</b>" : ""}</div>
        <div class="sub mono">${barTxt}</div>
        <div class="bar${pend ? " pending" : ""}"><i style="width:${capped ? pct : Math.min(100, (s.credit / Math.max(cfg.minCredit * 4, 1e-6)) * 100).toFixed(1)}%"></i></div>
      </div>`);
    }
    $("track-list").innerHTML = rows.join("");
    $("track-n").textContent = `(n=${rows.length})`;

    const arows = alertEvents.slice(-40).reverse().map((ev) => {
      const src = ev.evidence === "temporal+detector" ? '<span class="tag tmp">来源 时序+检测</span>'
        : ev.evidence === "temporal" ? '<span class="tag tmp">来源 时序概率</span>'
        : ev.evidence === "none" ? '<span class="tag none">来源 无证据</span>'
        : '<span class="tag det fb">兜底 仅检测支 · 非时序确认</span>'; // T3+I5：判定来源必须可辨，兜底不得看起来像确认
      return `<div class="row${ev.fallback ? " fallback" : ""}"><div class="head">
          <b>f${ev.frame} T${ev.track}</b>
          <span><span class="mono">${(ev.frame / session.fps).toFixed(1)}s</span> ${src}</span></div>
        <div class="sub mono">credit ${ev.credit.toFixed(2)} ≥ min_credit ${cfg.minCredit} 触发 · 当帧 fused ${ev.score.toFixed(3)}（阈值 ${cfg.alertThreshold}）· n=${alertEvents.length}</div>
      </div>`;
    });
    $("alert-list").innerHTML = arows.join("")
      || '<div class="row sub">暂无告警 —— 可调低 alert_threshold 或切换 detection_mode 观察发射条件</div>';
    $("alert-n").textContent = `(n=${alertEvents.length})`;
  }

  function renderStatic() {
    $("mode-pill").textContent = cfg.mode;
    $("hud-fps").textContent = `fps ${session.fps}`;
    $("hud-latency").textContent = `average_latency_ms ${session.average_latency_ms}（演示值）`;
    const truth = tcnTruth();
    const tcnEl = $("hud-tcn");
    tcnEl.className = "mode-pill " + (truth === "scoring" ? "scoring" : truth === "loaded-not-scoring" ? "ns" : "off");
    tcnEl.textContent = truth === "scoring"
      ? "TCN 参与门控（tcn_enabled=true）"
      : truth === "loaded-not-scoring"
        ? "TCN 已载入 · 未评分（yolo_only 门控，模型不贡献判定）"
        : "TCN 未启用 · 未评分（tcn_enabled=false，时序概率恒缺失）";
    $("contract-note").textContent = contractBlurb();
    $("state-legend").innerHTML =
      '<span class="lg none">无时序证据</span><span class="lg low">证据低</span><span class="lg high">证据高</span><span class="lg alert">credit 达 min_credit</span>';
    $("hud-mode-note").textContent = cfg.mode === "yolo_only" ? "legacy 检测支演示：TCN 证据未参与门控"
      : cfg.mode === "tcn_only" ? "仅时序证据参与门控（暖机区无证据不发射；person_agnostic 对齐）"
      : "log-odds 融合 w·tcn+(1-w)·检测；缺时序证据不打分（§6.2.1），此时 alerts=0 是设计行为";
  }

  function bindRange(id, outId, key, fmt) {
    const el = $(id), out = $(outId);
    el.addEventListener("input", () => {
      cfg[key] = parseFloat(el.value);
      out.textContent = fmt(cfg[key]);
      frame = 0; resetRun();
    });
  }
  bindRange("cfg-threshold", "out-threshold", "alertThreshold", (v) => v.toFixed(2));
  bindRange("cfg-w", "out-w", "w", (v) => v.toFixed(2));
  bindRange("cfg-credit", "out-credit", "minCredit", (v) => v.toFixed(1));
  bindRange("cfg-resetbelow", "out-resetbelow", "resetBelow", (v) => v.toFixed(2));
  bindRange("cfg-decay", "out-decay", "decay", (v) => v.toFixed(2));
  bindRange("cfg-minlen", "out-minlen", "minLength", (v) => String(v));
  bindRange("cfg-cooldown", "out-cooldown", "cooldown", (v) => v.toFixed(1));

  $("cfg-mode").addEventListener("change", (e) => { cfg.mode = e.target.value; frame = 0; resetRun(); });
  $("cfg-contract").addEventListener("change", (e) => { cfg.contract = e.target.value; frame = 0; resetRun(); });
  $("cfg-tcn").addEventListener("change", (e) => { cfg.tcnEnabled = e.target.checked; frame = 0; resetRun(); });
  for (const [id, key] of [["show-boxes", "showBoxes"], ["show-tracks", "showTracks"], ["show-alerts", "showAlerts"]]) {
    $(id).addEventListener("change", (e) => { cfg[key] = e.target.checked; });
  }
  $("btn-play").addEventListener("click", () => { playing = true; });
  $("btn-pause").addEventListener("click", () => { playing = false; });
  $("btn-reset").addEventListener("click", () => { frame = 0; resetRun(); });

  function loop(ts) {
    if (!lastTs) lastTs = ts;
    acc += ts - lastTs; lastTs = ts;
    const step = 1000 / session.fps;
    let guard = 0;
    while (playing && acc >= step && guard < 4) { acc -= step; advance(); guard += 1; }
    requestAnimationFrame(loop);
  }
  // 调试钩子：供自动化回归与 F2 使用（window.__sim.step 可无头快进）
  window.__sim = {
    play: () => { playing = true; },
    pause: () => { playing = false; },
    step: (n = 1) => { for (let i = 0; i < n; i += 1) advance(); },
    cfg,
    state: () => ({
      frame, playing, alerts: alertEvents.length, tcnTruth: tcnTruth(),
      tracks: [...stats].map(([id, s]) => ({ id, credit: +s.credit.toFixed(2), state: s.state,
        above: s.above, pending: s.pending, emits: s.emits })),
    }),
  };

  resetRun();
  advance(); // 首帧即渲染（否则画布初始为黑）
  requestAnimationFrame(loop);

  // 演示数据路径扩展（F2.1）：URL 查询参数直达指定帧，无头截图与回归可复现告警态。
  // 例：http://localhost:8734/?f=200 快进到泳者B 溺水确认段；?f=3&mode=yolo_only 复现暖机兜底发射。
  try {
    const q = new URLSearchParams(location.search);
    if (q.get("mode")) { cfg.mode = q.get("mode"); $("cfg-mode").value = cfg.mode; }
    if (q.get("contract")) { cfg.contract = q.get("contract"); $("cfg-contract").value = cfg.contract; }
    if (q.has("tcn0")) { cfg.tcnEnabled = false; $("cfg-tcn").checked = false; }
    if (q.get("mode") || q.get("contract") || q.has("tcn0")) { frame = 0; resetRun(); advance(); }
    const f = parseInt(q.get("f"), 10);
    if (Number.isFinite(f) && f > 0) { playing = false; for (let i = 0; i < Math.min(f, session.frames - 1); i++) advance(); }
  } catch (e) { /* file:// 或无参数时忽略 */ }
})();
