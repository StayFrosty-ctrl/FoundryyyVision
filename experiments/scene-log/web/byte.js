// ByteTrack adapted to sparse video samples. Four independent position/velocity
// Kalman blocks represent center, aspect ratio and height with diagonal noise.
function byteTrack(frames, cadence=.5){
 const dims=b=>[(b.x+b.x2)/2,(b.y+b.y2)/2,(b.x2-b.x)/(b.y2-b.y),b.y2-b.y]
 const valid=b=>b.x2>b.x&&b.y2>b.y
 const iou=(a,b)=>{
  const area=r=>(r.x2-r.x)*(r.y2-r.y)
  const i=Math.max(0,Math.min(a.x2,b.x2)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y,b.y))
  return i/(area(a)+area(b)-i)
 }
 function predict(track){
  const h=track.state[3].x
  const [x,y,a,b]=track.state.map((s,k)=>{
   const q=k===2?.04:h*.08
   s.x+=s.v
   s.p+=2*s.c+s.r+q*q;s.c+=s.r;s.r+=q*q*.1
   return s.x
  })
  return {x:x-a*b/2,y:y-b/2,x2:x+a*b/2,y2:y+b/2}
 }
 function update(track,box){
  const z=dims(box)
  track.state.forEach((s,k)=>{
   const variance=s.p+(k===2?.1:z[3]*.05)**2
   const kp=s.p/variance,kv=s.c/variance,d=z[k]-s.x
   s.x+=kp*d;s.v+=kv*d
   s.r-=kv*s.c;s.c*=1-kp;s.p*=1-kp
  })
 }
 // Rectangular Hungarian assignment with a private unmatched option per row.
 function assign(cost){
  const n=cost.length,m=cost[0]?.length||0
  const u=new Float64Array(n+1),v=new Float64Array(m+1),p=new Int32Array(m+1),way=new Int32Array(m+1)
  for(let i=1;i<=n;i++){
   p[0]=i
   let j=0
   const best=new Float64Array(m+1).fill(Infinity),seen=new Uint8Array(m+1)
   do{
    seen[j]=1
    let delta=Infinity,next=0
    for(let k=1;k<=m;k++)if(!seen[k]){
     const d=cost[p[j]-1][k-1]-u[p[j]]-v[k]
     if(d<best[k]){best[k]=d;way[k]=j}
     if(best[k]<delta){delta=best[k];next=k}
    }
    for(let k=0;k<=m;k++)if(seen[k]){u[p[k]]+=delta;v[k]-=delta}else best[k]-=delta
    j=next
   }while(p[j])
   do{const prev=way[j];p[j]=p[prev];j=prev}while(j)
  }
  return p
 }
 let tracks=[],last=-Infinity,next=0
 return frames.map(f=>{
  if(f.cut||Math.abs(f.t-last-cadence)>.18)tracks=[]
  last=f.t
  tracks=tracks.filter(t=>f.t-t.lastStrong<=1.6)
  for(const t of tracks)t.pred=predict(t)
  const boxes=[],used=new Set()
  const strong=f.boxes.filter(b=>valid(b)&&(b.score??1)>=.45)
  // A sudden tall detection can enclose two people at a crossing. Preserve both
  // motion predictions until the detector separates them instead of learning
  // the size and velocity of a merged box. The raw detection stays in the log.
  function merged(b){
   if(cadence>.15||b.label!=='person')return false
   const h=b.y2-b.y
   return tracks.filter(t=>{
    if(t.label!==b.label||f.t-t.seen>.45)return false
    const [x,y,,s]=dims(t.pred)
    return s>0&&h>s*1.22&&x>=b.x-.06*s&&x<=b.x2+.06*s&&y>=b.y&&y<=b.y2
   }).length>=2
  }
  function stage(pool,observations,weak){
   if(!pool.length||!observations.length)return
   const gate=weak?.25:.1
   const costs=pool.map((t,r)=>observations.map(b=>{
    if(t.label!==b.label)return 10
    // At 2 Hz a pedestrian can move farther than one box width.
    const [x,y,,h]=dims(b),[u,v,,s]=dims(t.pred)
    if(!(s>0)||Math.abs(Math.log(h/s))>.48)return 10
    const distance=Math.hypot(x-u,y-v)/((s+h)/2)
    const proximity=.52-.65*distance
    const match=Math.max(iou(t.pred,b),proximity)*(weak?1:Math.sqrt(b.score??1))
    return match>=gate?1-match:10
   }).concat(pool.map((_,i)=>i===r?1-gate+.001:10)))
   const assigned=assign(costs)
   observations.forEach((b,j)=>{
    const t=pool[assigned[j+1]-1]
    if(!t)return
    update(t,b);used.add(b);t.seen=f.t
    if(!weak)t.lastStrong=f.t
    boxes.push({...b,trackId:t.id,weak})
   })
  }
  for(const b of strong)if(merged(b))used.add(b)
  stage(tracks,strong.filter(b=>!used.has(b)),false)
  stage(tracks.filter(t=>t.seen!==f.t&&f.t-t.seen<.7),
   (f.support||[]).filter(b=>valid(b)&&b.score>=.15&&b.score<.45),true)
  for(const b of strong)if(!used.has(b)){
   const id=next++,z=dims(b)
   tracks.push({id,label:b.label,lastStrong:f.t,seen:f.t,state:z.map((x,k)=>{
    const noise=k===2?.1:z[3]*.15
    return {x,v:0,p:noise**2,r:noise**2,c:0}
   })})
   boxes.push({...b,trackId:id,weak:false})
  }
  return {t:f.t,cut:f.cut,boxes}
 })
}
if(typeof module!=='undefined')module.exports=byteTrack
