// Run against serve.py with a temporary loopback Ollama stub.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const http=require('node:http')
let images=0
const stub=http.createServer(async(req,res)=>{
 if(req.url==='/api/tags')return res.end(JSON.stringify({models:[{name:'qwen2.5vl:7b'}]}))
 let body=''
 for await(const chunk of req)body+=chunk
 const data=JSON.parse(body)
 let response
 if(data.images){
  assert.ok(data.images[0].startsWith('/9j/'))
  images++
  response=JSON.stringify({activity:'Typing-like',evidence:'Test evidence'})
 }else{
  assert.equal(JSON.parse(data.prompt).events.length,4)
  assert.ok(!body.includes('private-note'))
  response='Test answer'
 }
 res.end(JSON.stringify({response}))
})
;(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/chromium'})
 try{
  await new Promise((resolve,reject)=>stub.once('error',reject).listen(11434,'127.0.0.1',resolve))
  const p=await browser.newPage()
  p.setDefaultTimeout(12000)
  await p.goto('http://127.0.0.1:8765')
  await p.waitForSelector('#model:text("ready")')
  await p.setInputFiles('#file','/tmp/train.webm')
  await p.waitForFunction(()=>document.querySelector('video').readyState>=2)
  await p.click('#vision')
  await p.waitForSelector('li:nth-child(4)')
  assert.equal(images,4)
  await p.click('summary')
  await p.fill('#notes','0-3 private-note')
  await p.fill('#question','What happened?')
  await p.click('#askAI')
  await p.waitForSelector('#answer:text("Test answer")')
  console.log('Passed simulated Ollama scan and Q&A')
 }finally{stub.close();await browser.close()}
})()
