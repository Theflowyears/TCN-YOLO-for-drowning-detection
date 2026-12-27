'use strict';
const el=id=>document.getElementById(id);
const video=el('video'),seek=el('seek'),chart=el('chart'),preview=el('preview');
let rows=[],row,trace,points=[],url,sourceHash,playing=false,start;
const level={tracking:'跟踪',yellow:'黄色疑似',red:'红色确认',lost:'跟踪中断',cleared:'已解除'};
const reasons={agreement:'双路一致',persistent_video:'视频内部确认',persistent_motion:'持续运动风险',video_review:'视频复查',motion:'运动异常',reliable_low:'持续低风险',lost:'无观测',
  no_motion:'缺少运动分支证据',unverified_person:'人员复核未通过',identity_ambiguous:'目标关联不确定',
  insufficient_duration:'高风险持续时间不足',below_threshold:'风险未达到确认阈值'};
const status={stable:'匹配稳定',ambiguous:'匹配歧义',pending:'等待匹配',motion_only:'仅运动',semantic_only:'仅视频'};
const fmt=v=>v==null?'—':Number(v).toFixed(3);
// V3 uses the full frame and four overlapping 60% detector crops.
function nearViewSize(box){
  if(!box)return false;
  const [l,t,r,b]=box,area=(r-l)*(b-t);
  return [[0,0,1],[0,0,.6],[.4,0,.6],[0,.4,.6],[.4,.4,.6]].some(([x,y,s])=>{
    const intersection=Math.max(0,Math.min(r,x+s)-Math.max(l,x))*Math.max(0,Math.min(b,y+s)-Math.max(t,y));
    return intersection/(area+s*s-intersection)>=.8;
  });
}
function loadTrace(){
  playing=false;
  trace=row[el('mode').value];
  el('caption').textContent=el('mode').selectedOptions[0].textContent;
  const ids=new Set(trace.observations.map(o=>o.track));
  const target=el('track');
  target.replaceChildren(...Array.from(ids,k=>new Option(k,k)));
  const notices=el('events');
  notices.replaceChildren();
  const largeBoxes=new Set(trace.observations.filter(o=>nearViewSize(o.box)).map(o=>o.frame+'/'+o.track));
  for(const item of trace.events){
    const btn=document.createElement('button');
    btn.className=item.level;
    btn.textContent=(item.frame/row.fps).toFixed(2)+' s · '+item.track+' '+(level[item.level]||item.level)+' '+(reasons[item.reason]||item.reason||'');
    if(largeBoxes.has(item.frame+'/'+item.track))btn.textContent+=' · 大框待查';
    btn.onclick=()=>{playing=false;target.value=item.track;seek.value=item.frame;selectTrack()};
    notices.append(btn);
  }
  if(!trace.events.length)notices.textContent='无告警事件';
  const issues=el('issues');
  issues.replaceChildren();
  function issue(label,f,id){
    if(!Number.isInteger(f)||f<0||f>=row.frame_count)return;
    const button=document.createElement('button');
    button.textContent=(f/row.fps).toFixed(2)+' s · '+label;
    button.onclick=()=>{
      if(el('mode').value!=='graded'){el('mode').value='graded';loadTrace()}
      playing=false;seek.value=f;
      if(id!=null)target.value=id;
      selectTrack();
    };
    issues.append(button);
  }
  for(const w of row.wrong_targets||[])issue('错人 · '+w.track,w.frame,w.track);
  for(const d of row.diagnostics||[]){
    if(d.red_delay==null&&d.source_frames)issue(d.scored_frames===0?'无目标观测':d.yellow_delay==null?'黄红均漏报':'红色漏报',d.source_frames[0]-row.start_frame);
  }
  el('diagnosis').hidden=!issues.childElementCount;
  selectTrack();
}
function selectTrack(){
  points=trace.observations.filter(o=>o.track===el('track').value);
  draw();
}
function clip(){
  row=rows[Number(el('clip').value)];
  el('compare').disabled=!row.reference?.observations;
  el('compare').checked=!el('compare').disabled;
  seek.max=row.frame_count-1;seek.value=0;
  const modes={graded:'当前决策',motion_result:'A 运动系统',semantic_result:'B 视频系统（内部）'};
  el('mode').replaceChildren(...Object.keys(modes).filter(k=>row[k]).map(k=>new Option(modes[k],k)));
  loadTrace();
}
function drawImage(){
  if(!row)return;
  const compare=el('compare').checked&&!!row.reference;
  el('reference').hidden=!compare;
  el('views').classList.toggle('compare',compare);
  renderFrame(preview,trace,false);
  if(compare)renderFrame(el('baseline'),row.reference,true);
}
function renderFrame(canvas,result,baseline){
  const ctx=canvas.getContext('2d');
  ctx.clearRect(0,0,960,540);
  ctx.font='bold 20px system-ui';
  if(video.readyState>=2 && sourceHash===row.video_sha256&&!video.seeking)ctx.drawImage(video,0,0,960,540);
  else{ctx.fillStyle='#d9edff';ctx.font='20px system-ui';ctx.fillText('轨迹视图 · 载入匹配的原视频后显示画面',25,45)}
  function box(coords,id,color,width){
    const [x,y,r,b]=coords;
    ctx.strokeStyle=ctx.fillStyle=color;ctx.lineWidth=width;
    ctx.strokeRect(x*960,y*540,(r-x)*960,(b-y)*540);
    const l=Math.max(0,Math.min(x*960,945-ctx.measureText(id).width)),t=Math.max(24,y*540-5);
    ctx.fillStyle='#102d43d9';ctx.fillRect(l,t-21,ctx.measureText(id).width+6,25);
    ctx.fillStyle=color;ctx.fillText(id,l+3,t);
  }
  for(const o of result.observations){
    if(o.frame!==+seek.value)continue;
    const coords=baseline?o.box:(o[el('box').value]||o.box);
    const selected=!baseline&&o.track===el('track').value;
    const color=o.motion_id!=null?'#68baff':'#53f4bd';
    const mark=({red:' · 红',yellow:' · 黄'})[o.level]||'';
    if(!baseline&&o.partner_box&&o.match==='stable'&&el('link').checked){
      const p=o.partner_box;
      ctx.beginPath();ctx.strokeStyle='#ffd974';ctx.lineWidth=selected?4:2;
      ctx.moveTo((coords[0]+coords[2])*480,(coords[1]+coords[3])*270);
      ctx.lineTo((p[0]+p[2])*480,(p[1]+p[3])*270);ctx.stroke();
      box(p,'B:'+o.semantic_id,'#53f4bd',selected?4:2);
    }
    box(coords,o.track+mark,color,selected?5:2);
  }
}
function draw(){
  if(!row)return;
  const f=+seek.value,ctx=chart.getContext('2d');
  const x=t=>40+t/Math.max(row.frame_count-1,1)*905;
  const y=p=>192-172*p;
  ctx.clearRect(0,0,960,215);ctx.font='15px system-ui';
  for(const p of [0,.25,.5,.75,1]){
    ctx.fillStyle='#667789';ctx.fillText(String(p),0,y(p)+5);ctx.fillStyle='#dde6ed';ctx.fillRect(40,y(p),905,1);
  }
  for(const [k,color] of [['risk','#943bab'],['motion','#2665db'],['semantic','#00876b']]){
    ctx.strokeStyle=color;ctx.lineWidth=k==='risk'?5:2;ctx.beginPath();
    let prev=null;
    for(const o of points){
      if(o[k]==null||(k==='semantic'&&o.valid_semantic===false)){prev=null;continue}
      if(prev===null||o.frame-prev>row.fps*.4)ctx.moveTo(x(o.frame),y(o[k]));
      else ctx.lineTo(x(o.frame),y(o[k]));
      prev=o.frame;
    }
    ctx.stroke();
  }
  ctx.fillStyle='#102d43';ctx.fillRect(x(f),10,2,188);
  const o=points.find(t=>t.frame===f);
  el('time').textContent='原帧 '+(row.start_frame+f)+' · '+(f/row.fps).toFixed(2)+' s';
  el('stats').textContent=o?[level[o.level],status[o.match]+' · '+fmt(o.match_confidence),
    'A '+(o.motion_id??'—')+'　B '+(o.semantic_id??'—'),'运动 '+fmt(o.motion)+'　视频 '+(o.valid_semantic===false?'—':fmt(o.semantic)),
    nearViewSize(o.box)?'原始框接近整幅画面或切片，请核对人员位置。':'',
    nearViewSize(o.partner_box)?'关联视频框接近整幅画面或切片。':'',
    o.video_mask?'视频实拍 '+o.video_steps+'/16 帧'+(o.video_steps<8?' · 弱证据':''):'',
    o.video_mask?o.video_mask.map(v=>v?'●':'○').join('')+'  ○ 缺帧':'',
    '决策 '+fmt(o.risk),o.disagreement?'两路分歧':'',o.recheck_confidence!=null?'局部复查 '+fmt(o.recheck_confidence):o.review_requested?'建议局部复查':'',o.vessel?'船只区域重叠':'',
    o.identity!=null?'片段身份 '+o.identity:'',
    o.solo_votes!=null?'持续高分 '+o.solo_votes+' 票　快速确认 '+(o.fast_votes??'—')+' 票':'',
    o.block_reason==='confirmed'?'算法已确认，待人工核实':o.block_reason?'未确认原因 · '+(reasons[o.block_reason]||o.block_reason):'',
    !o[el('box').value]?'当前观测回退到原始框':''].filter(Boolean).join('\n'):'当前帧无此目标观测';
  if(video.readyState>=1&&sourceHash===row.video_sha256)video.currentTime=(row.startTime??row.start_frame/row.fps)+f/row.fps;
  drawImage();
}
el('data').onchange=async e=>{
  try{
    const obj=JSON.parse(await e.target.files[0].text());rows=obj.rows;
    rows.forEach((r,i)=>{
      const c=obj.clocks?.[i];
      r.startTime=c && c.video_sha256===r.video_sha256 && c.start_frame===r.start_frame &&
        c.frames===r.frame_count && c.fps===r.fps && Number.isFinite(c.start_time_s) ? c.start_time_s : null;
    });
    el('clip').replaceChildren(...rows.map((r,i)=>new Option((i+1)+' · '+r.video_sha256.slice(0,12)+' · '+r.start_frame,i)));
    clip();
  }catch{el('note').textContent='请检查推理记录格式。'}
};
el('file').onchange=async e=>{
  const file=e.target.files[0];
  const bytes=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
  sourceHash=Array.from(new Uint8Array(bytes),i=>i.toString(16).padStart(2,'0')).join('');
  if(url)URL.revokeObjectURL(url);
  url=URL.createObjectURL(file);video.src=url;video.onloadeddata=draw;video.onseeked=drawImage;
};
el('clip').onchange=clip;el('track').onchange=selectTrack;el('mode').onchange=loadTrace;
for(const key of ['link','box','compare'])el(key).onchange=draw;
for(const [id,direction] of [['prev',-1],['next',1]])el(id).onclick=()=>{
  const p=(direction<0?[...points].reverse():points).find(o=>(o.frame-seek.value)*direction>0);
  if(p){seek.value=p.frame;seek.oninput()}
};
seek.oninput=()=>{playing=false;draw()};
chart.onclick=e=>{seek.value=(e.offsetX/chart.clientWidth*960-40)/905*seek.max;seek.oninput()};
function tick(now){
  if(!playing)return;
  const f=Math.round((now-start)/1000*row.fps);
  if(+seek.value!==f){seek.value=f;draw()}
  if(f>=+seek.max)playing=false;
  else requestAnimationFrame(tick);
}
el('play').onclick=()=>{
  if(!row)return;
  playing=!playing;
  if(playing){start=performance.now()-seek.value/row.fps*1000;requestAnimationFrame(tick)}
};
