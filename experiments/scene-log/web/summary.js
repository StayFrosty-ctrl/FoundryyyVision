// Short image-plane tracks, discarded across cuts, gaps and ambiguous matches.
// Do not treat a track as a persistent identity.
function sceneSummary(samples,events=[],duration=0,reviewed=[]) {
 const frames=[...samples.values()].sort((a,b)=>a.t-b.t)
 const seen=new Set(),paths=[],encounters=[]
 let pairs=[],opening=[]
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
   nearby.push({a,b,x,y,scale,gap:Math.abs(a.x-b.x)})
  }
  if(f.cut){pairs=[];opening=[]}
  // Follow each side of a close pair for two samples. Require both
  // detections to move outward, so a simple camera pan is insufficient.
  const continuing=[]
  for(const seed of opening){
   if(f.t-seed.last>.8||f.t<=seed.last)continue
   const next=seed.sides.map((prev,i)=>{
    const dir=i?1:-1
    return people.filter(p=>p.h>seed.scale*.7&&p.h<seed.scale*1.5&&
     Math.abs(p.y-seed.y)<seed.scale*.34&&dir*(p.x-prev)>seed.scale*.04&&
     dir*(p.x-prev)<seed.scale*.52)
     .sort((a,b)=>Math.abs(a.x-prev)-Math.abs(b.x-prev))[0]
   })
   if(!next.every(Boolean))continue
   const sides=next.map(p=>p.x)
   if(!seed.step){continuing.push({...seed,sides,last:f.t,step:1});continue}
   const {start,x,y,scale,gap}=seed
   if(sides[1]-sides[0]<gap+.75*scale||encounters.some(e=>
    e.end>=start-.5&&Math.hypot(e.x-x,e.y-y)<scale*.55))continue
   encounters.push({start,end:f.t,x,y,scale,n:3,kind:'separation'})
  }
  opening=continuing.concat(nearby.filter(p=>p.gap<p.scale*.43).map(p=>({
   x:p.x,y:p.y,scale:p.scale,gap:p.gap,start:f.t,last:f.t,sides:[p.x-p.gap/2,p.x+p.gap/2]
  })))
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
   }else nextPairs.push({x,y,scale,start:f.t,end:f.t,n:1})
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
    const prediction=Math.hypot(x-p.x,y-p.y)
    const distance=people.length===1&&active.length===1?Math.min(prediction,Math.hypot(last.x-p.x,last.y-p.y)):prediction
    const cost=distance+.03*Math.abs(Math.log(ratio))
    if(ratio>.62&&ratio<1.6&&cost<.028+dt*.17)possible.push({cost,track,p})
   }
  }
  const used=new Set(),assigned=new Set()
  for(const m of possible.sort((a,b)=>a.cost-b.cost)){
   if(used.has(m.track)||assigned.has(m.p))continue
   if(possible.some(n=>n!==m&&(n.p===m.p||n.track===m.track)&&Math.abs(n.cost-m.cost)<.008))continue
   used.add(m.track);assigned.add(m.p);m.track.push(m.p)
  }
  // A third track closes the gap to two other visible detections.
  for(const path of used){
   if(path.length<4)continue
   const end=path.at(-1),begin=path.at(-4)
   for(const g of nearby){
    if(g.a===end||g.b===end)continue
    const distance=p=>Math.hypot(p.x-g.x,p.y-g.y)
    if(distance(end)>.85*g.scale||distance(begin)<1.15*g.scale||
     Math.abs(end.y-g.y)>.45*g.scale||end.h/g.scale<.65||end.h/g.scale>1.6||
     !people.some(p=>p!==end&&distance(p)<.52*g.scale))continue
    if(!encounters.some(e=>e.kind==='approach'&&f.t-e.end<2&&Math.hypot(e.x-g.x,e.y-g.y)<g.scale))
     encounters.push({kind:'approach',start:begin.t,end:f.t,t:f.t,x:g.x,y:g.y,scale:g.scale*1.35})
    break
   }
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
 // Measure movement relative to the person's image height. Use short
 // continuous paths only. An apparent return is not proof of identity.
 const routes=[]
 for(const path of paths){
  let lastTurn=-Infinity
  for(let i=2;i<path.length-2;i++){
   const b=path[i],a=path[Math.max(0,i-3)],c=path[Math.min(path.length-1,i+3)]
   if(b.t-lastTurn<2||b.t-a.t<.9||c.t-b.t<.9)continue
   const dx=b.x-a.x,dy=b.y-a.y,ex=c.x-b.x,ey=c.y-b.y
   const u=Math.hypot(dx,dy),v=Math.hypot(ex,ey)
   if(Math.min(u,v)<b.h*.42||dx*ex+dy*ey>-.72*u*v)continue
   const progress=p=>(p.x-b.x)*dx+(p.y-b.y)*dy
   if(progress(path[i-1])>0||progress(path[i+1])>0)continue
   routes.push({kind:'return',start:a.t,end:c.t,t:b.t,x:b.x,y:b.y,scale:b.h*1.55})
   lastTurn=b.t
  }
 }
 encounters.push(...routes)
 encounters.sort((a,b)=>a.start-b.start)
 const clock=t=>[Math.floor(t/60),Math.floor(t%60)].map(n=>String(n).padStart(2,'0')).join(':')
 const fragments=reviewed.map(note=>note.detail)
 const nearbyHit=encounters.find(e=>!e.kind)
 if(!reviewed.length&&nearbyHit)fragments.push('Two person boxes appeared close near '+clock(Math.round(nearbyHit.start))+'. Review for interaction.')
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
// Keep high-volume, single-model proposals in the queue. Only summarize
// track evidence with rule support in combined mode, plus stable pose hits.
function reviewTimeline(candidates,arms,reviewed,combined){
 const phrases={return:'possible double-back',approach:'approach to a pair',
  separation:'close pass',reach:'both people appeared to reach toward each other',wrists:'possible hand movement between two people'}
 const items=[],counts={}
 const pending=[...candidates,...arms.filter(e=>e.steady&&e.kind==='wrists'||e.kind==='reach'&&e.source==='Sustained mutual reach')]
 for(const e of pending.sort((a,b)=>(a.t??a.start)-(b.t??b.start))){
  const t=e.t??e.start,kind=e.kind
  if(!Object.hasOwn(phrases,kind)||!Number.isFinite(t)||kind==='reach'&&e.source!=='Sustained mutual reach')continue
  if(combined&&e.source==='TCN'&&e.turnEvidence!=='supported')continue
  if(reviewed.some(r=>Math.abs(t-r.t)<1&&
    (r.kind===kind||kind==='wrists'&&(!r.kind||r.kind==='handshake'))&&
    (!Number.isFinite(r.x)||Math.hypot(e.x-r.x,e.y-r.y)<e.scale)))continue
  if((counts[kind]||0)>=2||items.some(i=>i.kind===kind&&Math.abs(i.t-t)<1))continue
  counts[kind]=(counts[kind]||0)+1
  items.push({t,kind,detail:phrases[kind]+' at '+t.toFixed(1)+'s'})
 }
 return items
}
function routeKind(q){
 if(/double.?back|doubled back|loop|turn(ed)? (back|around)|revers|retrac/.test(q))return 'return'
 if(/approach|joined|walked (up|toward)|exchange|hand.?off/.test(q))return 'approach'
 if(/separat|parted|close pass|contact|bump/.test(q))return 'separation'
}
function routeText(kind,hits){
 const label={return:'Possible double-back',approach:'Approach to a pair',separation:'Close pass and separation'}[kind]
 const matches=hits.filter(e=>e.kind===kind)
 const primary=matches.filter(e=>!e.turnEvidence||e.turnEvidence==='supported')
 const times=primary.map(e=>(e.t??e.start).toFixed(1)+'s')
 if(kind==='return'&&primary.length<matches.length){
  const main=times.length?label+' · '+times.slice(0,4).join(', ')+(times.length>4?' and '+(times.length-4)+' more':'')+'. ':''
  const n=matches.length-primary.length
  return main+n+(n===1?' weaker candidate remains':' weaker candidates remain')+' in the review queue.'
 }
 return times.length?label+' · '+times.slice(0,4).join(', ')+(times.length>4?' and '+(times.length-4)+' more':'')+'.':''
}
function answerScene(q,s){
 const kind=routeKind(q)
 if(kind){
  const detail=routeText(kind,[...s.reviewed,...s.encounters])
  return (detail||'No matching movement flagged in these samples.')+(kind==='return'?'':' Movement alone cannot verify a greeting, contact or transfer.')
 }
 const greeting=s.reviewed?.find(e=>!e.kind||e.kind==='handshake')
 if(/shak|shook|greet|meet/.test(q)&&greeting)return greeting.detail
 if(!s.frames)return 'Play the video or scan it first.'
 if(/shak|shook|hand.?off|exchang|meet|greet/.test(q))return s.encounters.some(e=>!e.kind)?'Close encounter detected. Review the footage to determine contact.':'No verified contact. The detector may miss brief gestures.'
 if(/criminal|crime|rob|theft|thief|steal|suspicious|danger|nefarious|risk|probab/.test(q))return 'No validated incident forecast. '+(s.flags.length?s.flags.length+' watch-area intervals are available for review.':'No watch-area flags recorded.')
 if(/how many|count|number of people/.test(q))return 'Peak sustained person detections · '+s.peak+'. A unique visitor count is unavailable.'
 if(/stop|paus|linger/.test(q))return s.pauses.length?'Possible pause at '+s.pauses[0].start.toFixed(1)+' seconds. Check the footage.':'No stable three-second pause detected.'
 return s.summary
}
if(typeof module!=='undefined')module.exports={reviewTimeline,sceneSummary,answerScene,routeKind,routeText}
