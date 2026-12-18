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
