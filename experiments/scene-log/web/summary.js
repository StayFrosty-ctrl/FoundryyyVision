// Short image-plane tracks, discarded across cuts, gaps and ambiguous matches.
// Do not treat a track as a persistent identity.
function sceneSummary(samples,events=[],duration=0,reviewed=[]) {
 const frames=[...samples.values()].sort((a,b)=>a.t-b.t)
 const seen=new Set(),paths=[],encounters=[]
 let pairs=[]
 let active=[],peak=0,peakAt=0,prevCount=0,prevT=-5
 for(const f of frames){
  seen.add(Math.floor(f.t*2))
  const people=f.boxes.filter(b=>b.label==='person').map(b=>({
    x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,h:b.y2-b.y,t:f.t
  }))
  // A stable neighborhood of two boxes, not proof of physical contact.
  const nearby=[]
  for(let i=0;i<people.length;i++)for(let j=i+1;j<people.length;j++){
   const a=people[i],b=people[j],scale=Math.min(a.h,b.h)
   if(Math.abs(a.y-b.y)>scale*.45||Math.abs(a.x-b.x)>scale*.56||Math.abs(a.x-b.x)<scale*.13)continue
   const x=(a.x+b.x)/2,y=(a.y+b.y)/2
   nearby.push({x,y,scale})
  }
  if(f.cut)pairs=[]
  const linked=new Set()
  const nextPairs=[]
  for(const candidate of nearby){
   const {x,y,scale}=candidate
   const match=pairs.filter(p=>!linked.has(p)&&f.t-p.end<=.8&&
    Math.hypot(x-p.x,y-p.y)<scale*.32).sort((a,b)=>b.n-a.n)[0]
   if(match){
    linked.add(match);match.end=f.t;match.n++
    if(match.n>=3&&match.end-match.start>=1&&!match.logged){
     if(!encounters.some(e=>Math.abs(e.start-match.start)<1&&Math.hypot(e.x-x,e.y-y)<scale))encounters.push(match)
     match.logged=true
    }
    nextPairs.push(match)
   }else nextPairs.push({...candidate,start:f.t,end:f.t,n:1})
  }
  pairs=nextPairs
  const sustained=f.t-prevT<=.85&&!f.cut?Math.min(people.length,prevCount):0
  if(sustained>peak){peak=sustained;peakAt=prevT}
  prevCount=people.length;prevT=f.t
  active=f.cut?[]:active.filter(track=>f.t-track.at(-1).t<=.85)
  const possible=[]
  for(const track of active){
   const last=track.at(-1),prior=track.at(-2)
   const dt=f.t-last.t
   const factor=prior?Math.min(1.5,dt/(last.t-prior.t)):0
   const x=last.x+factor*(last.x-(prior||last).x)
   const y=last.y+factor*(last.y-(prior||last).y)
   for(const p of people){
    const ratio=p.h/last.h
    const cost=Math.hypot(x-p.x,y-p.y)+.03*Math.abs(Math.log(ratio))
    if(ratio>.62&&ratio<1.6&&cost<.028+dt*.17)possible.push({cost,track,p})
   }
  }
  const used=new Set(),assigned=new Set()
  for(const m of possible.sort((a,b)=>a.cost-b.cost)){
   if(used.has(m.track)||assigned.has(m.p))continue
   if(possible.some(n=>n!==m&&(n.p===m.p||n.track===m.track)&&Math.abs(n.cost-m.cost)<.008))continue
   used.add(m.track);assigned.add(m.p);m.track.push(m.p)
  }
  for(const p of people)if(!assigned.has(p)){const track=[p];active.push(track);paths.push(track)}
 }
 const directions=new Set(),pauses=[]
 for(const path of paths){
  if(path.length<4)continue
  const dx=path.at(-1).x-path[0].x
  if(Math.abs(dx)>.21)directions.add(dx>0?'right':'left')
  let start=0
  for(let i=1;i<path.length;i++){
   const a=path[start],b=path[i]
   if(Math.hypot(a.x-b.x,a.y-b.y)>Math.min(.032,a.h*.22)){start=i;continue}
   if(b.t-a.t>=3&&i-start>=5){pauses.push({start:a.t,end:b.t});break}
  }
 }
 const clock=t=>[Math.floor(t/60),Math.floor(t%60)].map(n=>String(n).padStart(2,'0')).join(':')
 const fragments=reviewed.map(note=>note.detail)
 if(!reviewed.length&&encounters.length)fragments.push('Two person boxes remained close near '+clock(Math.round(encounters[0].start))+'. Review for interaction.')
 if(peak)fragments.push('Peak across two consecutive samples · '+peak+(peak===1?' person':' people')+' detected near '+clock(Math.round(peakAt))+'.')
 const movement=directions.size===2?'People appear to move in both directions across the view.':directions.size?'A person appears to move toward the '+[...directions][0]+' of the frame.':''
 if(movement)fragments.push(movement)
 if(pauses.length)fragments.push('One person appears stationary for at least three seconds near '+clock(Math.round(pauses[0].start))+'.')
 const flags=events.filter(e=>e.alert)
 if(flags.length)fragments.push('Review '+flags.length+' watch-area interval'+(flags.length===1?'':'s')+' starting at '+clock(flags[0].start)+'.')
 const vehicles=[...new Set(events.filter(e=>['truck','car','motorcycle','bus'].includes(e.label)).map(e=>e.label))]
 if(vehicles.length)fragments.push('Vehicle tags include '+vehicles.join(', ')+'.')
 const cuts=events.filter(e=>e.cut)
 if(cuts.length)fragments.push('Possible view change at '+clock(cuts[0].start)+'.')
 const coverage=Number.isFinite(duration)&&duration>0?Math.min(100,100*seen.size/Math.ceil(duration*2)):0
 return {summary:fragments.join(' ')||'No sustained activity recognized in these samples.',
  peak,peakAt,movement,pauses,flags,coverage,encounters,reviewed,frames:frames.length}
}
function answerScene(q,s){
 if(/shak|shook|greet|meet/.test(q)&&s.reviewed?.length)return s.reviewed[0].detail
 if(!s.frames)return 'Play the video or scan it first.'
 if(/shak|shook|hand.?off|exchang|meet|greet/.test(q))return s.encounters.length?'Close encounter detected. Review the footage to determine contact.':'No verified contact. The detector may miss brief gestures.'
 if(/criminal|crime|rob|theft|thief|steal|suspicious|danger|nefarious|risk|probab/.test(q))return 'No validated incident forecast. '+(s.flags.length?s.flags.length+' watch-area intervals are available for review.':'No watch-area flags recorded.')
 if(/how many|count|number of people/.test(q))return 'Peak sustained person detections · '+s.peak+'. A unique visitor count is unavailable.'
 if(/stop|paus|linger/.test(q))return s.pauses.length?'Possible pause at '+s.pauses[0].start.toFixed(1)+' seconds. Check the footage.':'No stable three-second pause detected.'
 return s.summary
}
if(typeof module!=='undefined')module.exports={sceneSummary,answerScene}
