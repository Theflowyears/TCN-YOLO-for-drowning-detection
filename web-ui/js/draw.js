"use strict";
const colors = {tracking:"#4addff", yellow:"#ffcf38", red:"#ff405d", cleared:"#5684b1", lost:"#8492a1"};
const phases = {tracking:"跟踪", yellow:"疑似", red:"确认告警", cleared:"解除", lost:"失联"};
function paintVideo(canvas, image, rows, history, options) {
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  ctx.drawImage(image, 0, 0, w, h);
  for (const r of rows) {
    const [,id,[a,b,c,d],,,level] = r;
    const color = colors[options.alerts ? level : "tracking"];
    if (options.tracks) {
      ctx.beginPath();
      for (const old of history) {
        if (old[1] !== id) continue;
        const [l,t,u,v] = old[2];
        ctx.lineTo(w*(l+u)/2, h*(t+v)/2);
      }
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke();
    }
    if (!options.boxes) continue;
    ctx.lineWidth = id===options.selected ? 5 : 2;
    ctx.strokeStyle=color; ctx.strokeRect(w*a,h*b,w*(c-a),h*(d-b));
    const label = "#" + id + (options.alerts ? "  " + phases[level] : "");
    ctx.font="bold 16px Segoe UI, Microsoft YaHei";
    const len=ctx.measureText(label).width+14, x=Math.max(0,Math.min(w-len,a*w)), y=Math.max(0,b*h-24);
    ctx.fillStyle=color; ctx.fillRect(x,y,len,24);
    ctx.fillStyle=level==="red" && options.alerts ? "white" : "#101a33";
    ctx.fillText(label,x+7,y+18);
  }
}
function paintChart(canvas, rows, frame, total, selected, threshold) {
  const ratio = window.devicePixelRatio || 1;
  const w=canvas.clientWidth,h=canvas.clientHeight;
  canvas.width=w*ratio; canvas.height=h*ratio;
  const ctx=canvas.getContext("2d"); ctx.scale(ratio,ratio);
  const x=f=>f*w/total, y=s=>8+(1-s)*(h-18);
  for (const tick of [0,.25,.5,.75,1,threshold]) {
    ctx.strokeStyle=tick===threshold?"#da960e":"#e6ecf3";
    ctx.beginPath(); ctx.moveTo(0,y(tick)); ctx.lineTo(w,y(tick));ctx.stroke();
  }
  const maxima=new Map();
  for (const r of rows) {
    if(selected!==null && r[1]!==selected) continue;
    const pair=maxima.get(r[0]) || [0,0];
    maxima.set(r[0],[Math.max(pair[0],r[4]),Math.max(pair[1],r[3])]);
  }
  for (let i=0;i<2;i++) {
    ctx.strokeStyle=i?"#e8394f":"#245fe7"; ctx.lineWidth=1.6; ctx.beginPath();
    let prev=-100;
    for (const [f,p] of maxima) {
      if (f-prev>8) ctx.moveTo(x(f),y(p[i])); else ctx.lineTo(x(f),y(p[i]));
      prev=f;
    }
    ctx.stroke();
  }
  ctx.strokeStyle="#182638";ctx.beginPath();ctx.moveTo(x(frame),0);ctx.lineTo(x(frame),h);ctx.stroke();
}
