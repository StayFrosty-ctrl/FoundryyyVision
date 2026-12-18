// Decode sample pixels independently. No reviewed notes or cached item flags.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const {smallItems,repeatedItems}=require('./details.js')
const frames=vm.runInNewContext(fs.readFileSync(__dirname+'/sample-frames.js','utf8')+';sampleFrames')
const size=768*576*4
const bytes=fs.readFileSync(0)
assert.equal(bytes.length,size*frames.length)
frames.forEach((s,i)=>{
 const input=bytes.subarray(i*size,(i+1)*size)
 s.items=smallItems(input,768,576,s.boxes)
 assert.deepEqual(smallItems(input,768,576,[]),[])
})
const hits=repeatedItems(frames)
assert.ok(hits.some(h=>h.shape==='narrow'&&h.start<=3.75&&h.end>=3.75&&Math.abs(h.originX-.53)<.055))
assert.ok(hits.some(h=>h.shape==='broad'&&h.start<3.5&&h.end>4.5&&h.originX>.8))
assert.deepEqual(repeatedItems(frames.slice(0,1)),[])
console.log('Paper-shape regression passed. Candidate intervals:',hits.length)
