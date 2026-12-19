const assert=require('node:assert/strict'),fs=require('node:fs'),crypto=require('node:crypto')
const {inferPack,peaks}=require('./ensemble-worker')
const {doc,c,run}=require('./studio-fixture.cjs')('#machine')
const labels=['handshake','hug','kick','point','punch','push','background']
const config={models:[1,3,5,7],cut:.38,spacing:3,independent:false}
const sha=crypto.createHash('sha256').update(fs.readFileSync(__dirname+'/sample.mp4')).digest('hex')
const meta={video_sha256:sha,config,labels,duration:20,windows:40,schema:'temporal-scan-v1'}
const empty=Array.from({length:40},()=>[0,0,0,0,0,0,1])
const burst=empty.map((r,i)=>[0,1,4,5,12,13].includes(i)?[1,0,0,0,0,0,0]:r)
assert.deepEqual(peaks({...meta,probabilities:burst}).map(r=>r.t),[.25,6.25])
assert.throws(()=>inferPack(meta,new Float32Array(10)))
c.fresh={...meta,probabilities:empty,alerts:[]}
run('applyScan(fresh,fresh.video_sha256,"Test")')
assert.match(doc.modelState.textContent,/No action alerts/)
assert.throws(()=>run('applyScan(fresh,"b".repeat(64),"Test")'))
assert.throws(()=>run('applyScan({...fresh,probabilities:[[0]]},fresh.video_sha256,"Test")'))
doc.scanSeek.value=34;doc.scanSeek.oninput()
assert.equal(doc.v.currentTime,17.25)
assert.match(doc.windowScore.textContent,/background 1.000/)
run("currentURL='blob:new';reset();studio.loaded()")
assert.equal(doc.scanSeek.hidden,true)
assert.equal(run('modelReport'),null)
assert.equal(run('currentBrief().pairReview.length'),0)
console.log('Suppression, scan validation, seek and video reset passed')
if(process.argv[2]){
 const read=name=>fs.readFileSync(__dirname+'/ensemble/'+name)
 const gpu=JSON.parse(fs.readFileSync(process.argv[2]))
 const manifest=JSON.parse(read('sample.json')),buf=read('sample.bin')
 assert.equal(manifest.video_sha256,sha)
 assert.equal(crypto.createHash('sha256').update(buf).digest('hex'),manifest.sha256)
 const fresh=inferPack(manifest,new Float32Array(buf.buffer,buf.byteOffset,buf.length/4))
 if(manifest.comparison){
  const file=read('interaction.bin')
  assert.equal(crypto.createHash('sha256').update(file).digest('hex'),manifest.comparison.sha)
  const compare=require('./ensemble-worker').compareActions
  assert.throws(()=>compare(fresh,new Float32Array(42)))
  compare(fresh,new Float32Array(file.buffer,file.byteOffset,file.length/4))
  const expected=JSON.parse(fs.readFileSync(__dirname+'/../benchmark/results/interaction/neural.json')).sample
  let delta=0
  for(const [i,row] of fresh.pairs.candidates.entries()){
   const logits=expected[i],sorted=logits.slice().sort((a,b)=>b-a)
   assert.equal(row.neural.label,manifest.comparison.labels[logits.indexOf(sorted[0])])
   assert.equal(row.neural.verified,false)
   assert.equal(row.interaction.verified,false)
   delta=Math.max(delta,Math.abs(row.neural.margin-(sorted[0]-sorted[1])))
  }
  assert.ok(delta<.0001)
  console.log('Neural margin parity across 21 windows',delta)
 }
 assert.deepEqual(fresh.alerts,gpu.alerts)
 assert.equal(fresh.windows,40)
 const diffs=fresh.probabilities.flat().map((x,i)=>Math.abs(x-gpu.probabilities.flat()[i]))
 const delta=Math.max(...diffs)
 assert.ok(delta<.0001)
 c.fresh=fresh
 run("currentURL=null;reset();seedDemo();studio.loaded();applyScan(fresh,fresh.video_sha256,'Browser')")
 assert.equal(run('currentBrief().reviewed.length'),0)
 assert.equal(run('currentBrief().pairReview.length'),2)
 assert.equal(run('currentBrief().pairReview[1].conflict'),true)
 doc.v.paused=false
 for(const t of [4,17.3]){
  doc.v.currentTime=t
  run('studio.clock('+t+')')
  assert.equal(doc.layer.children.filter(e=>e.className==='cuePointer').length,2)
 }
 assert.match(doc.brief.textContent,/double-back/)
 assert.match(doc.brief.textContent,/arm spread/)
 assert.doesNotMatch(doc.brief.textContent,/Reviewed sample/)
 console.log('Max score difference',delta,'for',diffs.length,'scores')
 console.log(doc.brief.textContent)
}
if(process.argv[2]){
 assert.equal(doc.pairTable.children.length,22)
 assert.match(doc.trackHealth.textContent,/14 temporary track IDs.*0.5s/)
 assert.equal(run("Array.from(auditHits(evidenceReport(),'temporal')).length"),21)
 doc.pairTable.children.find(b=>b.children[0].textContent==='17.3s').click()
 assert.equal(doc.v.currentTime,17.3)
 run("asked='how many handshakes';dirty=true;report()")
 assert.match(doc.answer.textContent,/17.3s/)
 assert.match(doc.answer.textContent,/conflicting/)
 run("currentURL='blob:other';reset();studio.loaded()")
 assert.equal(doc.pairTable.children.length,0)
 console.log('Fresh pair comparison, query, click-through and clearing passed')
}
