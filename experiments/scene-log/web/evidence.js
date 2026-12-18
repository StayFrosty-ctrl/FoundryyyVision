// Shared browser and batch event proposals, in normalized picture coordinates.
function trackEvidence(frames){
 const paths=new Map(),holders=new Map(),pairs=new Map(),events=[]
 const center=b=>[(b.x+b.x2)/2,(b.y+b.y2)/2]
 const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
 const push=(map,id,row)=>{if(!map.has(id))map.set(id,[]);map.get(id).push(row)}
 for(const f of frames){
  const strong=f.boxes.filter(b=>!b.weak)
  const people=strong.filter(b=>b.label==='person'&&b.pose)
  for(const b of strong){
   const [x,y]=center(b),h=b.y2-b.y
   push(paths,b.trackId,{t:f.t,x,y,h,label:b.label})
   if(['person','car','bus','truck','train','motorcycle','bicycle'].includes(b.label)||h>.35)continue
   const close=people.filter(p=>p.pose.slice(9,11).some(w=>w[2]>.35&&
    Math.hypot(Math.max(b.x-w[0],0,w[0]-b.x2),Math.max(b.y-w[1],0,w[1]-b.y2))<.09*(p.y2-p.y)))
   if(close.length)push(holders,b.trackId,{t:f.t,x,y,label:b.label,ids:close.map(p=>p.trackId)})
  }
  for(let i=0;i<people.length;i++)for(const b of people.slice(i+1)){
   const a=people[i],h=Math.min(a.y2-a.y,b.y2-b.y),gap=distance(center(a),center(b))
   if(gap>h||gap<.15*h)continue
   const ids=[a.trackId,b.trackId].sort((a,b)=>a-b)
   const wrists=p=>p.pose.slice(9,11).filter(w=>w[2]>.3)
   const matched=wrists(a).some(u=>wrists(b).some(v=>distance(u,v)<h*.14))
   if(matched)push(pairs,ids.join('-'),{t:f.t,x:(center(a)[0]+center(b)[0])/2,
    y:(center(a)[1]+center(b)[1])/2,scale:h,pair:ids})
  }
 }
 for(const [trackId,path] of paths){
  let start=0
  for(let i=1;i<path.length;i++){
   if(path[i].t-path[i-1].t>.7)start=i
   const a=path[start],b=path[i]
   if(i-start<2)continue
   if(Math.hypot(b.x-a.x,b.y-a.y)>Math.max(.035,.45*a.h)){
    events.push({kind:'movement',label:b.label,start:a.t,end:b.t,t:b.t,x:b.x,y:b.y,scale:b.h,trackId,source:'Tracked displacement'})
    start=i
   }else if(b.t-a.t>4)start++
  }
 }
 for(const rows of pairs.values()){
  let prev=null
  for(const r of rows){
   if(prev&&r.t-prev.end<.7){prev.end=r.t;prev.steady=true}
   else{prev={...r,kind:'wrists',start:r.t,end:r.t,steady:false,source:'Browser pose'};events.push(prev)}
  }
 }
 // Five consecutive observations: A, A, A+B, B, B. This is geometric
 // association only. A tracker switch or occlusion can still fool it.
 for(const [trackId,rows] of holders)for(let i=2;i+2<rows.length;i++){
  const [a,b,c,d,e]=rows.slice(i-2,i+3)
  if([a,b,c,d].some((r,j)=>rows[i-1+j].t-r.t>.68))continue
  if([a,b,d,e].some(r=>r.ids.length!==1)||c.ids.length!==2)continue
  const from=a.ids[0],to=e.ids[0]
  if(from===to||b.ids[0]!==from||d.ids[0]!==to||!c.ids.includes(from)||!c.ids.includes(to))continue
  events.push({kind:'transferReview',label:c.label,start:a.t,t:c.t,end:e.t,trackId,from,to,
   x:c.x,y:c.y,scale:.15,source:'Object and wrist proximity',verified:false})
 }
 return events.sort((a,b)=>a.t-b.t)
}
if(typeof module!=='undefined')module.exports=trackEvidence
