// These labels are used only AFTER the base-model benchmark. They never
// enter inference. Negatives reject the named movement only.
const fs=require('node:fs'),path=require('node:path')
const frames=JSON.parse(fs.readFileSync(path.join(__dirname,'../web/sample-frames.js'),'utf8').split('const sampleFrames=')[1].trim().replace(/;$/,''))
const window=frames.map(f=>({t:f.t,people:f.boxes}))
const labels=[
 ['return',7.75,.356,.357,true],
 ['approach',6.25,.628,.42,true],
 ['approach',14.75,.625,.38,true],
 ['separation',17.25,.565,.43,true],
 ['return',1.25,.98,.61,false],
 ['return',4.25,.98,.59,false],
 ['return',11.25,.59,.42,false],
 ['return',11.75,.95,.46,false],
 ['return',14.25,.88,.5,false],
 ['return',14.75,.94,.24,false],
 ['separation',2.75,.87,.54,false],
 ['separation',9.75,.68,.32,false],
 ['separation',17.75,.9,.23,false]
]
console.log(JSON.stringify({reviews:labels.map(([candidate,t,x,y,confirmed])=>({candidate,kind:candidate,t,x,y,confirmed,window}))}))
