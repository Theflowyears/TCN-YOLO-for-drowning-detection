// Browser-only smoke test. Synthetic decisions never enter the project registry.
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
(async()=>{
 const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||'chrome',headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:920}});
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
  await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  const waitImage=()=>page.waitForFunction(()=>!document.querySelector('#save').disabled,null,{timeout:4500});
  await waitImage(); await page.click('#save');
  assert.equal(await page.isDisabled('#export'),true);
  await page.click('#similar');await waitImage();assert.ok(await page.locator('#near a').count());
  await page.fill('#number','201');await page.press('#number','Enter');await waitImage();
  const before=await page.textContent('#boxes');
  const rect=await page.locator('#picture').boundingBox();
  await page.mouse.move(rect.x+10,rect.y+10);await page.mouse.down();await page.mouse.move(rect.x+55,rect.y+55);await page.mouse.up();
  assert.notEqual(await page.textContent('#boxes'),before);await page.click('#undo');assert.equal(await page.textContent('#boxes'),before);
  if(process.argv[3])await page.screenshot({path:process.argv[3]});
  await page.fill('#group','ui-test-only');await page.fill('#session_id','ui-test-only');
  if(before.startsWith('0 '))await page.check('#verified_empty');
  for(const id of ['license_ok','distinct_original','reviewed'])await page.check('#'+id);
  await page.click('#save');assert.equal(await page.isDisabled('#export'),false);
  const pending=page.waitForEvent('download',{timeout:4500});await page.click('#export');const download=await pending;
  const file=await download.path();const row=JSON.parse(fs.readFileSync(file,'utf8'));assert.equal(row.group,'ui-test-only');
  await page.reload();await waitImage();await page.setInputFiles('#resume',file);await page.waitForFunction(()=>document.querySelector('#notice').textContent.includes('已导入'),null,{timeout:4000});
  assert.ok((await page.textContent('#count')).includes('1 /'));
  await page.fill('#number','201');await page.press('#number','Enter');await waitImage();await page.click('#remove');
  assert.equal(await page.isDisabled('#export'),true);assert.deepEqual(errors,[]);console.log('OK',before,await page.textContent('#count'));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
