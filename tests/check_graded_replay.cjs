// Run with Node and Playwright installed. Works against file:// without a server.
const {chromium}=require("playwright");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
(async()=>{
 const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||"chrome",headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:900}});
  const errors=[];
  page.on("pageerror",err=>errors.push(String(err)));
  page.on("requestfailed",req=>errors.push(req.url().slice(0,120)));
  await page.goto(pathToFileURL(path.resolve(__dirname,"../web-ui/index.html")).href);
  for(let i=0;i<4;i++){
    if(i){await page.click("#choose");await page.click('[data-item="'+i+'"]');}
    await page.waitForSelector(".loading[hidden]",{state:"attached",timeout:6000});
    const expected=await page.evaluate(i=>gradedReplay.clips[clips[i].id].events.filter(e=>["red","yellow"].includes(e.level)).length,i);
    await page.locator("#scrub").evaluate(el=>{el.value=el.max;el.dispatchEvent(new Event("input"));});
    await page.waitForFunction(n=>Number(document.querySelector("#alert-count").textContent)===n,expected,{timeout:3000});
    console.log(i,expected,await page.textContent("#title"));
    await page.click("#btn-reset");await page.waitForTimeout(110);
    assert.equal(await page.textContent("#alert-count"),"0");
    await page.click("#next");await page.waitForTimeout(120);assert.equal(await page.inputValue("#scrub"),"1");
    await page.click("#history");await page.click("#close");
    await page.click("#btn-play");await page.waitForTimeout(420);await page.click("#btn-pause");
    assert.ok(Number(await page.inputValue("#scrub"))>1);
  }
  await page.click("#simulate");await page.locator("#preview").fill("0.5");await page.click("#restore");
  assert.equal(await page.textContent("#mode-pill"),"离线回放 · 10 Hz");
  if(await page.evaluate(()=>!!gradedReplay.comparison)){
    const before=await page.inputValue('#scrub');
    await page.click('#simulate');await page.selectOption('#policy-choice','1');
    assert.equal(await page.inputValue('#scrub'),before);
    assert.ok((await page.textContent('#param-list')).includes('0.85'));
  }
  const pending=page.waitForEvent("download",{timeout:5000});
  await page.click("#export");const downloaded=await pending;
  const record=JSON.parse(require("node:fs").readFileSync(await downloaded.path(),"utf8"));
  assert.ok(record.sha256 && record.events && record.policy);
  assert.equal(record.report_sha256,await page.evaluate(()=>(gradedReplay.comparison||gradedReplay).report_sha256));
  assert.deepEqual(errors,[]);
  if(process.argv[2])await page.screenshot({path:process.argv[2]});
 } finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});

