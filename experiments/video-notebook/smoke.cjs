const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const fs=require('node:fs')
;(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/chromium'})
 try{
  const p=await browser.newPage()
  p.setDefaultTimeout(25000)
  p.on('pageerror',console.error)
  await p.setContent(fs.readFileSync(__dirname+'/index.html','utf8'))
  async function open(path){
   await p.setInputFiles('#file',path)
   await p.waitForFunction(()=>document.querySelector('video').readyState>=2)
  }
  await open('/tmp/train.webm')
  await p.click("#scan")
  await p.waitForSelector("li button")
  await p.waitForSelector("#scan:enabled")
  assert.match(await p.textContent("ul"),/Low motion/)
  await p.locator("li button").first().click()
  await p.click("summary")
  await p.fill("#notes","0-6 example")
  for(const i of [0,0,3,3]){
   await p.locator('#labels button').nth(i).click()
   await p.waitForFunction(()=>!document.querySelector('#scan').disabled)
   console.log(await p.textContent('output'))
  }
  await p.click('#scan')
  await p.waitForSelector('output:text("No unused")')
  await open('/tmp/check.webm')
  await p.click('#scan')
  const download=p.waitForEvent('download')
  await p.click('#save')
  const data=JSON.parse(fs.readFileSync(await (await download).path()))
  console.log(data)
  async function ask(q){
   await p.fill("#question",q)
   await p.press("#question","Enter")
   return p.textContent("#answer")
  }
  assert.match(await ask("What did I type?"),/No text attached/)
  assert.match(await ask("What happened at 00:08?"),/Other movement/)
  await p.fill("#notes","0-6 hello")
  assert.match(await ask("What did I type at 4s?"),/hello/)
  assert.match(await ask("What did I type at 6s?"),/No attached text/)
  assert.deepEqual(data.map(x=>x.activity),['Holding still','Holding still','Other movement','Other movement'])
 }finally{await browser.close()}
})()
