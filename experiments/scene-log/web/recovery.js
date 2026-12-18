// A weak person box may support a short trajectory. It cannot seed an
// identity, affect occupancy, or trigger a watch-area alert directly.
function recoverTrackGaps(frames){
 const point=b=>({x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,h:b.y2-b.y})
 const strong=frames.map(f=>f.boxes.filter(b=>b.label==='person').map(point))
 function supported(b,i){
  const p=point(b)
  if(b.label!=='person'||!(b.score>=.22&&b.score<.45)||p.h<=0)return false
  const near=q=>Math.hypot(q.x-p.x,q.y-p.y)/p.h
  if(strong[i].some(q=>near(q)<.32))return false
  for(let l=1;l<=2&&i>=l;l++)for(let r=1;r<=2&&i+r<frames.length;r++){
   if(l+r>3)continue
   const span=frames.slice(i-l,i+r+1)
   if(span.some((f,k)=>k&&(f.cut||Math.abs(f.t-span[k-1].t-.5)>.18)))continue
   for(const a of strong[i-l])for(const c of strong[i+r]){
    if([a,c].some(q=>q.h/p.h<.65||q.h/p.h>1.55))continue
    if(near(a)>.6*l||near(c)>.6*r)continue
    if(near({x:(a.x*r+c.x*l)/(l+r),y:(a.y*r+c.y*l)/(l+r)})<.42)return true
   }
  }
  return false
 }
 return frames.map((f,i)=>({...f,boxes:f.boxes.concat((f.support||[]).filter(b=>supported(b,i)))}))
}
if(typeof module!=='undefined')module.exports=recoverTrackGaps

// Look for a person moving toward an established pair. During the
// final overlap one of the two people may have disappeared from view.
function groupArrival(tracked){
 const hits=[],history=[]
 const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y)
 const point=b=>({id:b.trackId,x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,h:b.y2-b.y})
 for(const f of tracked){
  if(f.cut||history.length&&Math.abs(f.t-history.at(-1).t-.5)>.18)history.length=0
  const now=new Map(f.boxes.map(b=>[b.trackId,point(b)]))
  history.push({t:f.t,now})
  if(history.length>4)history.shift()
  if(history.length<4)continue
  const [first,second,third]=history,initial=[...first.now.values()]
  const stable=initial.filter(p=>second.now.has(p.id)&&dist(p,second.now.get(p.id))<p.h*.15)
  for(let i=0;i<stable.length;i++)for(let j=i+1;j<stable.length;j++){
   const a=stable[i],b=stable[j],scale=(a.h+b.h)/2
   if(dist(a,b)>.65*scale||dist(a,b)<.22*scale||Math.abs(a.y-b.y)>.4*scale)continue
   if(![a,b].some(p=>now.has(p.id)&&dist(p,now.get(p.id))<scale*.28))continue
   const center={x:(a.x+b.x)/2,y:(a.y+b.y)/2}
   for(const p of initial){
    if(p.id===a.id||p.id===b.id||!now.has(p.id)||!second.now.has(p.id)||!third.now.has(p.id))continue
    const q=now.get(p.id)
    const d=[p,second.now.get(p.id),third.now.get(p.id),q].map(r=>dist(r,center)/scale)
    if(p.h/scale<.65||p.h/scale>1.65||d[0]<1||d[3]>.8||d[0]-d[3]<.4||
       d.slice(1).some((v,k)=>v>d[k]+.04))continue
    if(hits.some(e=>f.t-e.t<2&&dist(e,q)<scale))continue
    hits.push({start:first.t,end:f.t,t:f.t,x:q.x,y:q.y,scale:1.5*scale,kind:'approach',source:'Group approach'})
   }
  }
 }
 return hits
}
function extraMotion(frames,baseline,associate,tcn,model){
 const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y)
 const added=sizePeaks(associate(frames))
 const linked=associate(recoverTrackGaps(frames))
 const arrivals=groupArrival(linked)
 const recovered=frames.some(f=>f.support?.length)?
  tcn.detect(linked,model).filter(h=>h.kind==='return'&&h.score>=.7)
   .map(h=>({...h,source:'Recovered turn'})):[]
 for(const hit of arrivals.concat(recovered)){
  if(![...baseline,...added].some(e=>e.kind===hit.kind&&Math.abs((e.t??e.start)-hit.t)<=1.5&&dist(e,hit)<hit.scale*.65))added.push(hit)
 }
 return added
}
if(typeof module!=='undefined')Object.assign(module.exports,{groupArrival,extraMotion})

// A size peak can mean a change in distance, posture or camera zoom.
// Keep it distinct from a confirmed direction reversal.
function sizePeaks(tracked){
 const paths=new Map(),out=[]
 for(const f of tracked)for(const b of f.boxes){
  const p={t:f.t,x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,h:b.y2-b.y}
  if(!paths.has(b.trackId))paths.set(b.trackId,[])
  const path=paths.get(b.trackId)
  if(path.length&&p.t-path.at(-1).t>.7)path.length=0
  path.push(p)
  if(path.length>9)path.shift()
  if(path.length<9)continue
  const [a,before,,,peak,,,after,z]=path
  if(peak.h<.55||peak.h<1.19*Math.max(a.h,before.h,after.h,z.h))continue
  if(Math.min(path[3].h,path[5].h)<peak.h*.88||Math.hypot(z.x-a.x,z.y-a.y)<.12)continue
  if(out.some(e=>peak.t-e.t<3&&Math.hypot(e.x-peak.x,e.y-peak.y)<peak.h*.5))continue
  out.push({kind:'sizePeak',source:'Box height',start:a.t,end:z.t,t:peak.t,x:peak.x,y:peak.y,scale:peak.h})
 }
 return out
}
if(typeof module!=='undefined')module.exports.sizePeaks=sizePeaks
