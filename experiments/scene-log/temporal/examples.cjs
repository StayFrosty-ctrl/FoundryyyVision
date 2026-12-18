// Convert only spatially localized reviews to examples. Ambiguous manual
// annotations stay out of training until a reviewer selects a person.
const fs=require('node:fs')
const associate=require('../web/association')
const {windows,regularize}=require('../web/temporal')
function extract(reviews){
 const examples=[]
 for(const note of reviews){
  const kind=note.confirmed?note.kind:note.candidate
  if(!['return','approach','separation'].includes(kind)||typeof note.confirmed!=='boolean')continue
  if(![note.x,note.y,note.t].every(Number.isFinite)||!Array.isArray(note.window))continue
  const frames=note.window.map(f=>({t:f.t,cut:f.cut,boxes:f.people}))
  const distance=w=>Math.hypot(w.x-note.x,w.y-note.y)
  const choices=[...windows(note.tracked?associate(regularize(frames)):frames)].filter(w=>Math.abs(w.t-note.t)<.26&&distance(w)<.08)
    .sort((a,b)=>distance(a)-distance(b))
  if(!choices.length||choices.length>1&&distance(choices[1])-distance(choices[0])<.015)continue
  examples.push({kind,confirmed:note.confirmed,input:choices[0].input})
 }
 return examples
}
if(require.main===module){
 const examples=[]
 for(const file of process.argv.slice(2)){
  const {reviews}=JSON.parse(fs.readFileSync(file))
  const rows=extract(reviews)
  console.error('Used',rows.length,'of',reviews.length,'reviews')
  examples.push(...rows)
 }
 console.log(JSON.stringify(examples))
}
module.exports=extract
