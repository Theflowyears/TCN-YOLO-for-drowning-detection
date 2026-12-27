// 合成演示会话 —— 字段名对齐真实管线输出（coop TODO qoder 节 T6）：
// session = { frames, fps, average_latency_ms, tcn_enabled, class_names, width, height,
//             detections: Array[frames] -> [{bbox:[x,y,w,h], track_id, cls, yolo_confidence}],
//             tcn_probability: Array[frames] -> {track_id -> number|null}（null = 无时序证据/暖机区）,
//             tracks: [{id, name, start, end}] }
// 换真实数据时：以 outputs/reports/run_*.json 的同名字段替换 buildDemoSession() 的返回即可。
"use strict";

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildDemoSession() {
  const W = 960, H = 540, FRAMES = 300, FPS = 25;
  // T2：类别由数据携带，渲染端不得假设类别数量（person_agnostic 会话可只有 1 类）
  const class_names = ["Swimming", "Drowning", "Person out of water"];
  const tracks = [
    { id: 0, name: "swimmer-A", start: 0, end: 299 },
    { id: 1, name: "swimmer-B", start: 0, end: 299, distress_at: 120 },
    { id: 2, name: "bystander", start: 30, end: 299 },
  ];
  const rand = mulberry32(42);
  const detections = [];
  const tcn_probability = [];

  for (let f = 0; f < FRAMES; f++) {
    const dets = [];
    for (const t of tracks) {
      if (f < t.start || f > t.end) continue;
      // 演示 max_age 缺席语义：swimmer-B 在 f∈[200,208) 丢检 8 帧
      if (t.id === 1 && f >= 200 && f < 208) continue;

      let x, y, w, h, cls, conf;
      if (t.id === 0) { // 匀速游泳
        x = 90 + ((f * 2.6) % (W - 180)); y = 230 + Math.sin(f / 9) * 14;
        w = 46; h = 26; cls = 0; conf = 0.80 + rand() * 0.12;
      } else if (t.id === 1) { // f>=120 转溺水：原地摆动 + 间歇下沉
        const distress = f >= t.distress_at;
        if (distress) {
          const bob = Math.abs(Math.sin(f / 4.5));
          x = 640 + Math.sin(f / 3.2) * 8;
          y = 255 + bob * 24; w = 46 - bob * 8; h = 26 - bob * 12;
          cls = 1; conf = 0.56 + rand() * 0.14;
        } else {
          x = 300 + f * 1.3; y = 215 + Math.sin(f / 7) * 10;
          w = 46; h = 26; cls = 0; conf = 0.78 + rand() * 0.12;
        }
      } else { // 池岸站立
        x = 770; y = 72 + Math.sin(f / 22) * 3;
        w = 22; h = 56; cls = 2; conf = 0.88 + rand() * 0.08;
      }
      dets.push({
        bbox: [Math.round(x - w / 2), Math.round(y - h / 2), Math.round(w), Math.round(h)],
        track_id: t.id, cls, yolo_confidence: +conf.toFixed(3),
      });
    }
    detections.push(dets);

    const prob = {};
    for (const t of tracks) {
      if (f < t.start || f < 16) { prob[t.id] = null; continue; } // 暖机区：无时序证据
      if (t.id === 1) {
        const distress = f >= t.distress_at;
        const rise = distress ? Math.min(1, (f - t.distress_at) / 40) : 0;
        prob[t.id] = distress
          ? +(0.45 + 0.5 * rise + (rand() - 0.5) * 0.04).toFixed(3)
          : +(0.08 + rand() * 0.05).toFixed(3);
      } else if (t.id === 0) {
        prob[t.id] = +(0.06 + rand() * 0.04).toFixed(3);
      } else {
        prob[t.id] = +(0.03 + rand() * 0.03).toFixed(3);
      }
    }
    tcn_probability.push(prob);
  }

  return {
    frames: FRAMES, fps: FPS, average_latency_ms: 41.7, tcn_enabled: true,
    class_names, width: W, height: H, tracks, detections, tcn_probability,
  };
}
