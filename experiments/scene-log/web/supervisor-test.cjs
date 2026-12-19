const assert=require('node:assert/strict')
const {reviewPlan,compareCorrections}=require('./supervisor')
const continuous=require('./continuity')
const {doc,c,run}=require('./studio-fixture.cjs')('#machine')
const sha='a'.repeat(64)
const row={t:1,x:.5,y:.4,scale:.1,answer:'passing',pair:[1,2],gap:.07}
const group={duration:5,video_sha256:sha,candidates:[row]}
assert.equal(reviewPlan(group).length,0)
for(const name of ['point','push','kick','punch','hug','high five','kiss','handshake']){
 const plan=reviewPlan({...group,candidates:[{...row,answer:name}]})
 assert.equal(plan.length,1)
 assert.equal(plan[0].verified,false)
}
const conflict={...row,answer:'push',secondary:['A','A','A']}
const proposal=reviewPlan({...group,candidates:[conflict]})[0]
assert.match(proposal.title,/conflicting/)
assert.equal(reviewPlan({...group,candidates:[conflict,{...conflict,pair:[3,4]}]}).length,2)
const contact={...group,tracks:[.5,1,1.5].map((t,i)=>[t,[[1,.3,.3,.4,.5,.9],[2,i===1?.4:.6,.3,i===1?.5:.7,.5,.8]]])}
assert.equal(reviewPlan(contact)[0].title,'Brief encounter')
const example={schema:'review-example-v1',video_sha256:sha,proposal,outcome:'handshake',useForTest:true}
assert.equal(compareCorrections([example],group)[0].pass,false)
assert.equal(compareCorrections([example],contact)[0].pass,true)
assert.equal(compareCorrections([{...example,outcome:'dismiss'}],contact)[0].pass,false)
assert.equal(compareCorrections([example,example],contact).filter(r=>r.pass).length,1)
assert.throws(()=>compareCorrections([{...example,video_sha256:'b'.repeat(64)}],contact))
assert.equal(compareCorrections([{...example,outcome:'uncertain'}],group).length,0)
const box={label:'person',trackId:0,x:.2,y:.1,x2:.3,y2:.4}
const track=[{t:0,boxes:[box]},{t:.2,boxes:[]},{t:.4,boxes:[box]}]
assert.equal(continuous(track,.2)[1].boxes[0].estimated,true)
assert.equal(track[1].boxes.length,0)
for(const patch of [{cut:true},{boxes:[{...box,trackId:1}]}]){
 const f=[track[0],{...track[1],...patch},track[2]]
 assert.equal(continuous(f,.2)[1].boxes.length,f[1].boxes.length)
}
c.gpu=run('sampleMotion')
run('applyPairs(gpu,gpu.video_sha256)')
assert.match(doc.reviewHeading.textContent,/17.30s/)
const original=run('JSON.stringify(currentBrief().pairReview)')
doc.bridgeGaps.checked=true
doc.bridgeGaps.onchange()
assert.equal(run("displayTracks!==null"),true)
assert.equal(run('JSON.stringify(currentBrief().pairReview)'),original)
doc.reviewPlay.click()
assert.equal(doc.v.currentTime,17.3)
doc.reviewChoice.value='handshake';doc.reviewChoice.onchange()
assert.equal(run('reviewDesk.examples().length'),1)
doc.reviewNext.click()
assert.equal(doc.reviewChoice.value,'')
run("currentURL='blob:new';reset()")
assert.equal(run('reviewDesk.examples().length'),0)
assert.equal(doc.reviewDesk.hidden,true)
console.log('Supervisor discovery, comparison, correction replay, review UI and reset passed')
