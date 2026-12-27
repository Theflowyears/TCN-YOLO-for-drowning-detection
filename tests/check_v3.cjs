const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
const assert=require('node:assert/strict');
const obs={track:'A:11',frame:1,box:[.15,.21,.25,.32],filtered:[.17,.21,.27,.32],predicted:[.16,.22,.25,.31],
  semantic_id:'91',motion_id:'11',partner_box:[.18,.25,.29,.35],identity:'14',motion:.9,semantic:.4,risk:.8,match:'stable',
  level:'yellow',solo_votes:4,fast_votes:1,block_reason:'未满足持续时间'};
const trace={observations:[obs,{...obs,frame:6}],events:[]};
const fixture={rows:[{start_frame:9,frame_count:10,video_sha256:'a'.repeat(64),fps:10,graded:trace,reference:trace,
  motion_result:trace,semantic_result:trace,wrong_targets:[{track:'A:11',frame:1}],diagnostics:[{source_frames:[15,17],red_delay:null}]}]};
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
  const page=await browser.newPage();
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  await page.goto(pathToFileURL(path.resolve('web-ui/dual.html')).href);
  await page.setInputFiles('#data',{name:'mock.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(fixture))});
  await page.locator('#issues button').first().click();
  assert.match(await page.textContent('#stats'),/持续高分 4 票/);
  assert.match(await page.textContent('#stats'),/未满足持续时间/);
  const image=()=>page.locator('#preview').evaluate(c=>c.toDataURL());
  const raw=await image();
  await page.selectOption('#box','predicted');
  const predicted=await image();
  assert.ok(predicted!==raw);
  await page.selectOption('#box','filtered');
  const filtered=await image();
  assert.ok(filtered!==raw&&filtered!==predicted);
  await page.uncheck('#link');
  assert.ok(filtered!==await image());
  assert.ok(await page.isVisible('#baseline'));
  await page.uncheck('#compare');
  assert.ok(!await page.isVisible('#baseline'));
  await page.click('#next');assert.equal(await page.inputValue('#seek'),'6');
  await page.click('#prev');assert.equal(await page.inputValue('#seek'),'1');
  await page.selectOption('#mode','motion_result');
  await page.locator('#issues button').last().click();
  assert.equal(await page.inputValue('#mode'),'graded');
  assert.equal(await page.inputValue('#seek'),'6');
  await page.setViewportSize({width:370,height:800});
  await page.check('#compare');
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  if(process.argv[2]){
   await page.setInputFiles('#data',process.argv[2]);
   await page.waitForFunction(()=>document.querySelectorAll('#clip option').length>1);
   assert.equal(await page.locator('#clip option').count(),23);
   assert.ok(await page.isVisible('#baseline'));
  }
  assert.deepEqual(errors,[]);
  if(process.argv[3]){
   await page.setInputFiles('#data',process.argv[3]);
   const large=page.locator('#events button').filter({hasText:'大框待查'});
   await large.first().waitFor();
   assert.equal(await large.count(),23);
   await large.first().click();
   assert.match(await page.textContent('#stats'),/核对人员位置/);
   assert.deepEqual(errors,[]);
  }
  console.log('V3 browser checks passed');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
