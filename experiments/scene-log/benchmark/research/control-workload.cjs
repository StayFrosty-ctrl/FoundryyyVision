// Replay detections through the dashboard tracker at 2 Hz. Labels are not available here.
const fs=require('node:fs'),zlib=require('node:zlib')
const Context=require('../../web/context'),track=require('../../web/byte')
const dir=process.argv[2]+'/'
const data=zlib.gunzipSync(fs.readFileSync(dir+'controls.jsonl.gz')).toString().trim().split('\n').map(JSON.parse)
const pairs=fs.readFileSync(dir+'control-proposals.jsonl','utf8').trim().split('\n').map(JSON.parse)
if(data.length!==pairs.length||new Set(data.map(d=>d.sha)).size!==data.length)throw Error('Duplicate or missing control')
const counts={},examples=[]
let seconds=0,proposals=0,active=0,classified=0
for(const [i,d] of data.entries()){
 const frames=[]
 for(let j=0;Math.round(j*2.5)<d.frames.length;j++)frames.push({t:j/2,boxes:d.frames[Math.round(j*2.5)].map(([label,x,y,x2,y2,score])=>({label,x,y,x2,y2,score}))})
 const hits=Context.detect(track(frames))
 if(hits.length)active++
 for(const e of hits){
  counts[e.title]=(counts[e.title]||0)+1
  examples.push([d.name,e.t,e.title])
 }
 if(pairs[i].sha!==d.sha)throw Error('Different control')
 proposals+=pairs[i].events.length
 for(const e of pairs[i].events)if(e.temporal_action?.review){
  classified++
  examples.push([d.name,e.t,e.temporal_action.label])
 }
 seconds+=d.frames.length/5
}
console.log(JSON.stringify({clips:data.length,seconds:Math.round(seconds*10)/10,proposals,classified,active,counts,examples},null,2))
