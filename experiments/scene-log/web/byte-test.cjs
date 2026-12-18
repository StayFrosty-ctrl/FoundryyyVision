const assert=require('node:assert/strict'),track=require('./byte'),evidence=require('./evidence')
const b={label:'person',x:.1,y:.1,x2:.3,y2:.9,score:.8}
const frames=[0,1,2,3,4].map(i=>({t:i*.5,boxes:i===1?[]:[b],support:[{...b,score:.3}],cut:i===3}))
const linked=track(frames)
assert.equal(linked[1].boxes[0].weak,true)
assert.equal(linked[0].boxes[0].trackId,linked[2].boxes[0].trackId)
assert.notEqual(linked[2].boxes[0].trackId,linked[3].boxes[0].trackId)
assert.equal(track([frames[1]])[0].boxes.length,0)
const person=(trackId,close)=>({...b,trackId,x:b.x+trackId*.22,x2:b.x2+trackId*.22,
 pose:Array(17).fill([.5,.5,close?.95:0])})
const rows=frames.map(({t},i)=>({t,boxes:[person(1,i<=2),person(2,i>=2),
 {label:'book',trackId:3,x:.45,y:.45,x2:.55,y2:.55}]}))
assert.equal(evidence(rows).find(e=>e.kind==='transferReview').verified,false)
rows[2].boxes.pop()
assert.ok(!evidence(rows).some(e=>e.kind==='transferReview'))
console.log('Sparse tracking, cuts, weak support and transfer review passed')
// A merged box should not make a walker and a stationary person swap IDs.
const box=(x,y,h=.2)=>({...b,x:x-.04,x2:x+.04,y:y-h/2,y2:y+h/2})
const crossing=track(Array.from({length:15},(_,i)=>({t:i/10,boxes:
 i===7||i===8?[box(.51,.53,.28)]:[box(.5,.5),box(.29+i*.03,.56)]})),.1)
const stationary=crossing[0].boxes[0].trackId
assert.equal(crossing[7].boxes.length,0)
assert.equal(crossing[13].boxes.find(b=>b.x===.46).trackId,stationary)
assert.equal(crossing[13].boxes.length,2)
