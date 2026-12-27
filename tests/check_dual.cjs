const {chromium} = require('playwright');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
  const page=await browser.newPage();
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  await page.goto(pathToFileURL(path.resolve('web-ui/dual.html')).href);
  await page.setInputFiles('#data',process.argv[2]);
  await page.waitForSelector('#clip option',{state:'attached',timeout:10000});
  assert.equal(await page.locator('#clip option').count(),23);
  for(const key of ['motion_result','semantic_result','graded']){
    await page.selectOption('#mode',key);
    assert.ok(await page.locator('#track option').count());
  }
  await page.selectOption('#clip','1');
  if(await page.locator('#events button').count()){
    await page.locator('#events button').first().click();
    assert.ok((await page.textContent('#stats')).includes('运动'));
  }
  assert.deepEqual(errors,[]);
  console.log('OK 23 clips, three modes');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
