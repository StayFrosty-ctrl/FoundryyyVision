// Short tracklets with one-to-one assignment. Skip one missing detection,
// never extrapolate a box into the UI. Track IDs are local to this scan.
function associate(frames){
 let active=[],last=-Infinity,nextId=0
 return frames.map(f=>{
  if(f.cut||Math.abs(f.t-last-.5)>.18)active=[]
  last=f.t
  active=active.filter(a=>f.t-a.t<=1.15)
  const boxes=f.boxes.filter(b=>b.label==='person'&&b.y2>b.y&&b.x2>b.x).map(b=>({...b}))
  const points=boxes.map(b=>({x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,h:b.y2-b.y,t:f.t}))
  const pairs=[]
  for(const a of active){
   const dt=f.t-a.t
   for(const [i,p] of points.entries()){
    const scale=(p.h+a.h)/2
    const change=Math.abs(Math.log(a.h/p.h))
    const delta=Math.hypot(p.x-a.x,p.y-a.y)/scale
    if(change>.5||delta>1.4*dt)continue
    // Constant velocity helps crossings. Cap its penalty for sudden turns.
    const error=Math.hypot(p.x-a.x-dt*a.vx,p.y-a.y-dt*a.vy)/scale
    const cost=.35*delta+.65*Math.min(error,delta+.18)+.4*change+(dt>.75?.25:0)
    pairs.push({a,i,cost})
   }
  }
  const used=new Set()
  for(const {a,i} of pairs.sort((p,q)=>p.cost-q.cost)){
   if(used.has(a)||boxes[i].trackId!==undefined)continue
   const p=points[i],dt=p.t-a.t
   boxes[i].trackId=a.id
   used.add(a)
   Object.assign(a,{vx:(p.x-a.x)/dt,vy:(p.y-a.y)/dt},p)
  }
  for(const [i,b] of boxes.entries())if(b.trackId===undefined){
   b.trackId=nextId++
   active.push({...points[i],id:b.trackId,vx:0,vy:0})
  }
  return {t:f.t,cut:f.cut,boxes}
 })
}
if(typeof module!=='undefined')module.exports=associate

// Check a proposed reversal against the same short track on both sides.
// Uncorroborated proposals remain available for manual review.
function checkTurns(frames,hits){
 const at=new Map(frames.map((f,i)=>[Math.round(2*f.t),i]))
 const center=b=>[(b.x+b.x2)/2,(b.y+b.y2)/2]
 return hits.map(e=>{
  if(e.kind!=='return')return e
  const i=at.get(Math.round(2*e.t))
  const unknown={...e,turnEvidence:'incomplete'}
  if(i===undefined)return unknown
  const distance=b=>Math.hypot(center(b)[0]-e.x,center(b)[1]-e.y)
  const b=frames[i].boxes.slice().sort((a,b)=>distance(a)-distance(b))[0]
  if(b?.trackId===undefined||distance(b)>.35*(b.y2-b.y))return unknown
  const [x,y]=center(b)
  const legs=[]
  for(const sign of [-1,1]){
   let leg
   for(let j=1;j<=4;j++){
    const f=frames[i+j*sign]
    if(!f||(sign===1?f:frames[i-j+1]).cut||Math.abs(f.t-frames[i].t-j*sign*.5)>.18)break
    const point=f.boxes.find(p=>p.trackId===b.trackId)
    if(!point||j<2)continue
    const [u,v]=center(point)
    leg=[u-x,v-y]
   }
   if(!leg)return unknown
   legs.push(leg)
  }
  const [a,c]=legs, u=Math.hypot(...a),v=Math.hypot(...c)
  const reversal=Math.min(u,v)>.18*(b.y2-b.y)&&a[0]*c[0]+a[1]*c[1]>.35*u*v
  return {...e,turnEvidence:reversal?'supported':'weak'}
 })
}
if(typeof module!=='undefined')module.exports.checkTurns=checkTurns
