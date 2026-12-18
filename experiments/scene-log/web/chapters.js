// Build a compact edit list. The original recording stays in the video element.
function chapters(summary,events,duration){
 const candidates=[]
 function add(label,t,note,kind){
  if(Number.isFinite(t))candidates.push({label,t,note,kind,start:Math.max(0,t-1.5),end:Math.min(duration,t+3)})
 }
 for(const note of summary.reviewed||[])add(note.label||'Reviewed handshake',note.t,note.detail,note.kind||"handshake")
 for(const e of summary.pairReview||[])if(!e.conflict&&!(e.votes<2))add('Possible handshake',e.t,'Check for contact','handshake')
 for(const e of summary.gestures||[])if(e.salient)add(e.title,e.t,'Pose estimate · review',e.kind)
 for(const e of summary.evidence||[])if(e.kind==='transferReview')add('Possible holder change',e.t,'Compare before and after','transferReview')
 for(const hit of summary.encounters||[])if(hit.kind)add(({return:'Possible double-back',approach:'Approach to pair',separation:'Close pass'})[hit.kind],hit.t??hit.start,'Review movement · Contact unverified',hit.kind)
 const nearby=summary.encounters?.find(e=>!e.kind)
 if(!summary.reviewed?.length&&nearby)add('Possible interaction',nearby.start,'Nearby detections · Check for contact')
 for(const e of summary.flags.slice(0,6))add('Watch area',e.start,e.label+' detected for '+(e.end-e.start).toFixed(1)+'s')
 if(summary.peak)add('Peak activity',summary.peakAt,summary.peak+' person detections in consecutive samples')
 if(summary.pauses.length)add('Possible pause',summary.pauses[0].start,'Little movement in the image for 3s')
 for(const e of events.filter(e=>e.cut).slice(0,3))add('View change',e.start,'Large change across the image')
 for(const e of events.filter(e=>!e.cut&&!e.alert&&e.label!=='person'))add('Object sighting',e.start,e.label+' detected repeatedly')
 const picked=[]
 for(const item of candidates){
  if(!picked.some(old=>Math.abs(old.t-item.t)<2.5))picked.push(item)
  if(picked.length===6)break
 }
 return picked.sort((a,b)=>a.t-b.t)
}
function queryFootage(q,s,events,samples,duration){
 const hands=s.timeline?.filter(e=>e.kind==='wrists'||e.kind==='reach')||[]
 if(/exchange|hand.?off|chang(e|ed) hands|pass(ed)? (an? |the )?(item|object|something)|transfer/.test(q)){
  const marks=hands.map(e=>e.t.toFixed(1)+'s')
  return {answer:'No object transfer verified. '+(marks.length?
   'Review possible hand movements at '+marks.join(', ')+'. Arm movement alone cannot verify a handoff.':
   'Movement alone cannot verify a handoff.'),t:hands[0]?.t??s.encounters.find(e=>e.kind==='approach')?.t}
 }
 if(/shak|shook|greet|meet|interaction/.test(q)&&hands.length&&!s.reviewed.some(e=>!e.kind||e.kind==='handshake'))
  return {answer:'Possible interaction at '+hands[0].t.toFixed(1)+'s. '+(hands[0].kind==='reach'?'Both people appear to reach toward each other.':'Estimated wrists appear close.')+' Contact is unverified.',t:hands[0].t}
 const kind=routeKind(q)
 if(kind){
  const hit=[...s.reviewed,...s.encounters].find(e=>e.kind===kind&&(!e.turnEvidence||e.turnEvidence==='supported'))
  return {answer:answerScene(q,s),t:hit?.t??hit?.start}
 }
 if(/shak|shook|greet|meet|interaction/.test(q))return {answer:answerScene(q,s),t:s.reviewed?.find(e=>!e.kind||e.kind==='handshake')?.t??s.encounters?.[0]?.start}
 if(/paper|sheet|rolled|holding|carrying|white item/.test(q))return {answer:s.objects||'No repeated white shapes verified. Small items can be missed.',t:s.details?.[0]?.start}
 const match=q.match(/\b(?:(\d+):([0-5]\d)|(\d+(?:\.\d+)?)\s*(?:seconds?|s)\b)/)
 if(match){
  const t=match[3]?+match[3]:Number(match[1])*60+Number(match[2])
  if(t>=duration)return {answer:'That time is beyond the end of this recording.'}
  let nearest=null
  for(const f of samples.values())if(!nearest||Math.abs(f.t-t)<Math.abs(nearest.t-t))nearest=f
  if(!nearest||Math.abs(nearest.t-t)>.5)return {answer:'No sample close enough to that time. Scan the full video to check.',t}
  const names=new Map()
  for(const b of nearest.boxes)names.set(b.label,(names.get(b.label)||0)+1)
  const labels=Array.from(names,([label,n])=>label+' × '+n).join(', ')
  return {answer:'Nearest sample at '+nearest.t.toFixed(2)+'s · '+(labels||'No supported objects detected')+'.',t:nearest.t}
 }
 const object=q.match(/\b(cars?|trucks?|buses|bus|bicycles?|motorcycles?|dog|backpacks?|suitcases?|vehicles?)\b/)
 if(object){
  const name=['bus','buses'].includes(object[1])?'bus':object[1].replace(/s$/,'')
  const found=events.filter(e=>!e.alert&&(name==='vehicle'?['car','truck','bus','motorcycle'].includes(e.label):e.label===name))
  return {answer:found.length?found.length+' intervals with repeated '+name+' detections. First sighting at '+found[0].start.toFixed(1)+'s. Tags alone cannot verify vehicle direction or identity.':'No repeated '+name+' detections in the samples.',t:found[0]?.start}
 }
 if(/zone|watch area/.test(q))return {answer:s.flags.length+' intervals met the current watch rule.',t:s.flags[0]?.start}
 return {answer:answerScene(q,s),t:/paus|stop/.test(q)?s.pauses[0]?.start:/how many|peak/.test(q)&&s.peak?s.peakAt:undefined}
}
if(typeof module!=='undefined')module.exports={chapters,queryFootage}
