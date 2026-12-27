"use strict";
(() => {
  const $ = id => document.getElementById(id), loading=document.querySelector(".loading");
  const scene=$("scene"), shell=$("dialog"), chart=$("chart");
  let bundle=gradedReplay,policy=bundle.policy;
  const seconds=t=>Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0")+"."+Math.floor(t*10%10);
  const explanation={supported:"复核通过",unverified_person:"人员复核不足",unconfirmed:"跟踪待确认",weak_only:"仅弱检测",credit:"积分通过",fast:"连续强证据",lost:"未再观测到",cleared:"动作分持续回落",raised_motion:"举手与动作联合确认"};
  let video, meta, data, pos=0, current, selected=null, playing=false, clock, request=0, version=0;
  let simulated=false, preview=policy.suspect;
  const currentFrame=()=>video.frames[pos][0];
  const notifications=()=>data.events.filter(e=>["red","yellow"].includes(e.level));
  function iconize() {
    for (const el of document.querySelectorAll("[data-icon]")) {
      const shape=iconPaths[el.dataset.icon];
      if (shape) el.outerHTML='<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+shape+'</svg>';
    }
  }
  function modal(title,content) {
    pause(); $("dialog-title").textContent=title; $("body").innerHTML=content;
    if(!shell.open) shell.showModal();
  }
  function save(url,name) {
    const a=document.createElement("a"); a.href=url; a.download=name; a.click();
  }
  function pause() {
    playing=false;
    $("btn-play").hidden=false; $("btn-pause").hidden=true;
  }
  function list(items) {
    return items.map(e=>'<button class="alert" data-jump="'+e.frame+'"><span class="symbol" style="background:'+colors[e.level]+';color:#142238">#'+Number(e.track)+'</span><span class="desc"><strong>'+phases[e.level]+'</strong><small>'+explanation[e.reason]+(e.possible_duplicate_of?' · 可能重复':'')+'</small></span><time>'+seconds(e.frame/video.fps)+'</time></button>').join("") || '<div class="empty">当前无记录</div>';
  }
  function updateMarks() {
      $("marks").innerHTML=notifications().map(e=>'<b style="left:'+100*e.frame/video.frame_count+'%;background:'+colors[e.level]+'"></b>').join("");
  }
  function draw() {
    if(!video || !current) return;
    const f=currentFrame(),rows=data.rows.filter(r=>r[0]===f);
    const history=data.rows.filter(r=>r[0]<=f && r[0]>=f-video.fps*1.5);
    paintVideo(scene,current,rows,history,{boxes:$("show-boxes").checked,tracks:$("show-tracks").checked,alerts:$("show-alerts").checked,selected});
    paintChart(chart,data.rows,f,video.frame_count,selected,preview);
    $("frame-label").textContent="源帧 "+(video.start_frame+f);
    $("elapsed").textContent=seconds(f/video.fps);
    $("duration").textContent=" / "+seconds(video.frame_count/video.fps);
    $("scrub").value=pos;
    const filter=$("filter").value;
    const visible=rows.filter(r=>filter==="all" || (filter==="high"?r[5]==="red":r[5]!=="tracking"));
    $("track-count").textContent=visible.length;
    $("track-list").innerHTML=visible.map(r=>'<button class="track '+(selected===r[1]?"selected":"")+'" data-track="'+Number(r[1])+'"><b>#'+Number(r[1])+'</b><span class="tag" style="background:'+colors[r[5]]+';color:#16243a">'+phases[r[5]]+'</span><small>'+explanation[r[6]]+'</small><span class="value">'+r[4].toFixed(2)+'</span></button>').join("") || '<div class="empty">此帧无符合筛选的目标</div>';
    const active=notifications().filter(e=>e.frame<=f);
    $("alert-count").textContent=active.length;
    $("alert-list").innerHTML=list(active.slice().reverse());
    $("mode-pill").textContent=simulated?"模拟阈值 · 仅预览":"离线回放 · 10 Hz";
    $("hud-tcn").textContent=simulated?"动作分过线 "+rows.filter(r=>r[4]>=preview).length+" 人":"黄色疑似 · 红色确认";
    $("legend").innerHTML='<span style="color:#245fe7">动作分</span> <span style="color:#e8394f">复核后</span> <span style="color:#a56700">参考线 '+preview.toFixed(2)+'</span>';
    $("param-list").innerHTML="<dt>疑似阈值</dt><dd>"+policy.suspect+" · "+policy.votes+"/5"+"</dd><dt>确认阈值</dt><dd>"+policy.confirm+"</dd><dt>积分 / 强证据</dt><dd>"+policy.credit+" / "+policy.fast+"</dd><dt>冷却</dt><dd>"+policy.cooldown+" 秒</dd>";
  }
  async function seek(i) {
    if(!video) return;
    const sequence=++request;
    const next=Math.min(video.frames.length-1,Math.max(0,i));
    const img=new Image(); img.src=video.frames[next][2];
    try { await img.decode(); } catch { pause(); loading.textContent="帧解码失败";loading.hidden=false;return; }
    if(sequence!==request)return;
    pos=next; current=img; loading.hidden=true; draw();
  }
  function jump(f) {
    pause();shell.close();
    if(video)seek(video.frames.reduce((best,r,i)=>Math.abs(r[0]-f)<Math.abs(video.frames[best][0]-f)?i:best,0));
  }
  async function openClip(item) {
    pause();shell.close();loading.hidden=false;loading.textContent="正在载入片段…";
    const cur=++version;request++;video=null;current=null;selected=null;
    try {
      if(!window.replays[item.id]) await new Promise((yes,no)=>{
        const tag=document.createElement("script");tag.src="media/"+item.id+".js";tag.onload=yes;tag.onerror=no;document.head.append(tag);
      });
      if(cur!==version)return;
      const loaded=window.replays[item.id], evidence=bundle.clips[item.id];
      if(!evidence || loaded.video_sha256!==evidence.sha256)throw Error("校验不符");
      meta=item;video=loaded; data=evidence;
      $("title").textContent=meta.title; $("location").textContent=meta.location;
      $("type").textContent=video.split==="test"?"回归样例":"开发样例";
      $("source").textContent="DVIDS · "+meta.code;
      $("scrub").max=video.frames.length-1;
      updateMarks();
      jump(meta.focus);
    } catch { loading.textContent="无法载入或校验片段，请检查导出文件"; }
  }
  async function loop(t) {
    if(!playing || !video)return;
    if(pos===video.frames.length-1) {
      if($("loop").getAttribute("aria-pressed")==="true"){await seek(0);clock=performance.now();}
      else return pause();
    } else {
      const wait=(video.frames[pos+1][0]-currentFrame())*1000/video.fps/Number($("speed").value);
      if(t-clock>=wait){clock+=wait;await seek(pos+1);}
    }
    if(playing)requestAnimationFrame(loop);
  }
  function play() {
    if(!video || playing)return;
    if(pos===video.frames.length-1){seek(0).then(play);return;}
    playing=true; $("btn-play").hidden=true;$("btn-pause").hidden=false;
    clock=performance.now();requestAnimationFrame(loop);
  }
  function choose() {
    modal("片段库",'<div class="picker">'+clips.map((c,i)=>'<button class="clip" data-item="'+i+'"><img alt="" src="'+c.poster+'"><span class="row">'+c.title+'</span><small>'+c.location+' · '+seconds(c.duration)+'</small></button>').join("")+"</div>");
  }
  function settings() {
    modal("模拟调试","<p>移动参考线可查看当前帧的动作分过线人数。模拟只改变图表参考线，正式告警记录保持冻结。</p><label>动作分参考线 <input id='preview' type='range' min='.1' max='1' step='.01' value='"+preview+"'> <output id='value'>"+preview.toFixed(2)+"</output></label><p id='howmany'></p><button id='restore' class='btn'>恢复冻结值</button>");
    if(gradedReplay.comparison && video){
      const chooser=document.createElement('select'); chooser.id='policy-choice';
      chooser.setAttribute('aria-label','冻结回放方案');
      const choices=[gradedReplay,gradedReplay.comparison];
      for(const [i,b] of choices.entries()){
        const p=b.policy;
        chooser.add(new Option(`方案 ${i+1} · 疑似 ${p.suspect}（${p.votes}/5） · 确认 ${p.confirm}`,String(i),false,bundle===b));
      }
      chooser.onchange=()=>{
        const next=choices[Number(chooser.value)],item=next.clips[meta.id];
        if(!item || item.sha256!==video.video_sha256)throw Error('来源不一致');
        bundle=next; policy=next.policy; data=item; simulated=false; preview=policy.suspect;
        selected=null; updateMarks(); draw(); shell.close();
      };
      const label=document.createElement('p');label.textContent='切换实际回放方案会同步更新告警记录与导出结果。';
      $('body').prepend(label,chooser);
    }
    $("preview").oninput=e=>{simulated=true;preview=Number(e.target.value);$("value").textContent=preview.toFixed(2);draw();$("howmany").textContent=$("hud-tcn").textContent;};
    $("restore").onclick=()=>{$("review").click();shell.close();};
  }
  $("review").onclick=()=>{simulated=false;preview=policy.suspect;draw();};
  $("btn-play").onclick=play;$("btn-pause").onclick=pause;
  $("library").onclick=$("choose").onclick=choose;
  $("settings").onclick=$("simulate").onclick=$("adjust").onclick=settings;
  $("close").onclick=()=>shell.close();
  $("history").onclick=()=>{if(video)modal("完整事件记录",list(data.events));};
  $("help").onclick=()=>modal("查看离线回放","<p>黄色为疑似，红色为系统确认告警。失联表示目标不再可见。此原型仅供研究。</p><p>点击记录跳转，点击目标切换单轨趋势。空格播放或暂停，方向键逐帧，Home 回到开头，F 全屏，S 保存截图。动作分不是溺水概率。</p>");
  $("prev").onclick=()=>{pause();seek(pos-1);}; $("next").onclick=()=>{pause();seek(pos+1);};
  $("btn-reset").onclick=()=>{pause();seek(0);}; $("scrub").oninput=e=>{pause();seek(+e.target.value);};
  $("loop").onclick=e=>e.currentTarget.setAttribute("aria-pressed",e.currentTarget.getAttribute("aria-pressed")!=="true");
  $("full").onclick=()=>document.fullscreenElement?document.exitFullscreen():$("player").requestFullscreen();
  $("photo").onclick=()=>{if(current)save(scene.toDataURL(),meta.id+"-"+currentFrame()+".png");};
  $("export").onclick=()=>{
    if(!video)return;
    const url=URL.createObjectURL(new Blob([JSON.stringify({clip:meta.id,source:video.source_url,start_frame:video.start_frame,fps:video.fps,policy,config:bundle.config,report_sha256:bundle.report_sha256,...data})],{type:"application/json"}));
    save(url,meta.id+".json");setTimeout(()=>URL.revokeObjectURL(url),1500);
  };
  chart.onclick=e=>{if(video)jump(e.offsetX/chart.clientWidth*video.frame_count);};
  document.addEventListener("click",e=>{
    const b=e.target.closest("button");if(!b)return;
    if(b.dataset.item!==undefined)openClip(clips[Number(b.dataset.item)]);
    if(b.dataset.jump!==undefined)jump(Number(b.dataset.jump));
    if(b.dataset.track!==undefined){selected=selected===b.dataset.track?null:b.dataset.track;draw();}
  });
  for(const id of ["filter","show-boxes","show-alerts","show-tracks"])$(id).onchange=draw;
  document.addEventListener("keydown",e=>{
    if(shell.open || e.target.matches("input,select"))return;
    const id=({" ":playing?"btn-pause":"btn-play",Home:"btn-reset",ArrowLeft:"prev",ArrowRight:"next",f:"full",s:"photo"})[e.key];
    if(id){e.preventDefault();$(id).click();}
  });
  window.addEventListener("resize",draw); iconize();$("review").classList.add("active");openClip(clips[0]);
})();
