// Spot-check preselected examples, not exhaustive labels.
const fs=require('node:fs')
const probes=require('./motion-probes.json')
const {sceneSummary}=require(process.argv[2])
let total=0,hit=0,seconds=0,empty=0
for(const file of process.argv.slice(3)){
 const id=require('node:path').basename(file).split('.')[0]
 const frames=JSON.parse(fs.readFileSync(file))
 seconds+=frames.length/2
 const flags=sceneSummary(frames).encounters.filter(e=>e.kind)
 total+=flags.length
 if(!frames.some(f=>f.boxes.some(b=>b.label==='person')))empty++
 for(const [,kind,t,x,y] of probes.filter(row=>row[0]===id)){
  const match=flags.some(e=>e.kind===kind&&Math.abs((e.t??e.start)-t)<=1.5&&Math.hypot(e.x-x,e.y-y)<=.18)
  if(match)hit++
  console.log(id,kind,match?'hit':'miss')
 }
 for(const e of flags)console.log(id,e.kind,e.t??e.start,e.x.toFixed(2),e.y.toFixed(2))
}
console.log({seconds,empty,total,hit})
