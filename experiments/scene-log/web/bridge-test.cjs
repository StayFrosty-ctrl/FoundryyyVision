// Connect the production dashboard handler to the real loopback HTTP transport.
// The server returns a previously captured GPU response. No CUDA is needed.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict')
const {spawn}=require('node:child_process')
const {once}=require('node:events')
const {webcrypto}=require('node:crypto')
const {doc,c,run}=require('./studio-fixture.cjs')('#machine')
const video=new Blob([fs.readFileSync(__dirname+'/sample.mp4')])
const origin='https://localhost'
async function check(){
 const server=spawn('python',['-u','-c',`
from bridge import handler, HTTPServer
from corpus import digest
import sys, json, secrets
report=json.load(open(sys.argv[1]))
def scan(p):
    assert digest(p)==report["video_sha256"]
    return report
key=secrets.token_urlsafe(32)
with HTTPServer(("127.0.0.1",8765),handler("https://localhost",key,scan)) as http:
    print(key,flush=True)
    http.serve_forever()
`,path.resolve(process.argv[2])],{cwd:path.join(__dirname,'../benchmark/lab'),stdio:['ignore','pipe','inherit']})
 try{
  const key=await Promise.race([once(server.stdout,'data').then(([b])=>b.toString().trim()),once(server,'exit').then(()=>{throw Error('Test port unavailable')})])
  let complete
  const done=new Promise(r=>{complete=r})
  const fetchAsset=async file=>new Response(fs.readFileSync(path.join(__dirname,file)))
  class Worker{
   postMessage(data){
    const self={postMessage:result=>{this.onmessage({data:result});complete()}}
    vm.runInNewContext(fs.readFileSync(__dirname+'/ensemble-worker.js','utf8'),{fetch:fetchAsset,self,crypto:webcrypto})
    self.onmessage({data})
   }
   terminate(){}
  }
  Object.assign(c,{Worker,AbortController,hashwasm:require('./sha256.js'),fetch:(url,opts)=>{
   if(url==='sample.mp4')return fetchAsset(url)
   assert.equal(url,'http://127.0.0.1:8765/scan')
   return fetch(url,{...opts,headers:{...opts.headers,Origin:origin}})
  }})
  await run('scoreSample()')
  await done
  assert.match(doc.modelSource.textContent,/Live classifiers/)
  assert.equal(doc.pairTable.children.length,22)
  c.file=video
  run("currentURL='blob:upload';localFile=file;reset();studio.loaded()")
  assert.equal(doc.pairTable.children.length,0)
  doc.gpuKey.value='wrong'
  await doc.gpuSubmit.onclick()
  assert.match(doc.gpuState.textContent,/Invalid temporary key/)
  doc.gpuKey.value=key
  await doc.gpuSubmit.onclick()
  assert.match(doc.gpuState.textContent,/Video hash verified/)
  assert.equal(doc.gpuKey.value,'')
  assert.equal(doc.pairTable.children.length,22)
  assert.equal(run('currentBrief().pairReview[1].t'),17.3)
  assert.equal(run('currentBrief().reviewed.length'),0)
  console.log('Worker, SHA check, authenticated loopback upload and captured GPU response passed')
 }finally{server.kill()}
}
check().catch(e=>{console.error(e);process.exitCode=1})
