// Valid temporal convolutions with kernel widths 3 and 3, then sigmoid.
const MotionTCN=(()=>{
 function scores(input,model){
  const [w,b,v,c]=model.params,out=c.slice()
  for(let i=0;i<3;i++){
   const h=b.slice()
   for(let k=0;k<12;k++){
    const x=input[i+(k>>2)][k%4]
    for(let j=0;j<h.length;j++)h[j]+=x*w[k][j]
   }
   for(let j=0;j<h.length;j++)if(h[j]>0){
    const row=v[i*h.length+j]
    for(let k=0;k<out.length;k++)out[k]+=h[j]*row[k]
   }
  }
  return out.map(z=>1/(1+Math.exp(-z)))
 }
 function people(f){
  return f.boxes.filter(b=>b.label==='person'&&b.y2>b.y&&b.x2>b.x)
   .map(b=>({x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,h:b.y2-b.y,trackId:b.trackId}))
 }
 const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y)
 // Start from each center detection and associate in both directions.
 // Accept a single interior dropout, never bridge a cut or a missing sample.
 function feature(group,anchor){
  const track=[null,null,anchor,null,null]
  for(const dir of [-1,1]){
   let prev=anchor
   for(let step=1;step<=2;step++){
    const i=2+dir*step
    let best=.74,choice=null
    const gap=step===2&&!track[2+dir]
    for(const p of group[i]){
     if(anchor.trackId!==undefined&&p.trackId!==anchor.trackId)continue
     if(p.h/anchor.h<.55||p.h/anchor.h>1.8)continue
     const predicted={x:2*prev.x-anchor.x,y:2*prev.y-anchor.y}
     const cost=(.6*dist(prev,p)+.4*dist(predicted,p))/anchor.h/(gap?2:1)+.18*Math.abs(Math.log(p.h/prev.h))
     if(cost<best){best=cost;choice=p}
    }
    if(choice){track[i]=choice;prev=choice}
   }
  }
  if(!track[0]||!track[4]||(!track[1]&&!track[3]))return null
  return track.map((p,i)=>{
   const a=p||{x:(track[i-1].x+track[i+1].x)/2,y:(track[i-1].y+track[i+1].y)/2}
   const distances=group[i].filter(q=>q!==p&&q.h/anchor.h>.55&&q.h/anchor.h<1.8)
    .map(q=>dist(a,q)/anchor.h).concat([2,2]).sort((a,b)=>a-b)
   return [(a.x-anchor.x)/anchor.h,(a.y-anchor.y)/anchor.h,...distances.slice(0,2)].map(x=>Math.max(-2,Math.min(2,x)))
  })
 }
 // Live playback may deliver many more observations than full scans.
 // Prefer the center of each half-second interval. Preserve any cut.
 function regularize(frames){
  const bins=new Map()
  for(const f of frames){
   const i=Math.floor(f.t*2),mid=i*.5+.25,old=bins.get(i)
   if(!old||f.cut||(!old.cut&&Math.abs(f.t-mid)<Math.abs(old.t-mid)))bins.set(i,f)
  }
  return Array.from(bins.values())
 }
 function* windows(frames){
  const group=[]
  let last=-Infinity
  for(const f of regularize(frames)){
   if(f.cut||Math.abs(f.t-last-.5)>.18)group.length=0
   last=f.t
   group.push({...f,people:people(f)})
   if(group.length>5)group.shift()
   if(group.length<5)continue
   const lists=group.map(g=>g.people)
   for(const p of lists[2]){
    const input=feature(lists,p)
    if(input)yield {input,t:group[2].t,x:p.x,y:p.y,scale:p.h*1.6,start:group[0].t,end:f.t}
   }
  }
 }
 function detect(frames,model){
  const hits=[]
  for(const item of windows(frames)){
   const values=scores(item.input,model)
   values.forEach((score,k)=>{
    if(score<model.thresholds[k])return
    const kind=model.classes[k]
    if(kind==='approach'&&!item.input.some(row=>row[3]<1))return
    if(kind==='separation'&&!item.input.some(row=>row[2]<.65))return
    const {input,...pos}=item
    const hit={...pos,kind,score,source:'TCN'}
    for(let i=hits.length-1;i>=0;i--){
     const other=hits[i]
     if(hit.t-other.t>1.5)break
     if(other.kind===kind&&dist(other,hit)<Math.max(hit.scale,other.scale)*.65){
      if(score<=other.score)return
      hits.splice(i,1)
      break
     }
    }
    hits.push(hit)
   })
  }
  return hits
 }
 function merge(rules,hits){
  const result=rules.map(r=>({...r,source:'Rule'}))
  for(const hit of hits){
   const match=result.find(e=>e.source==='Rule'&&e.kind===hit.kind&&Math.abs((e.t??e.start)-hit.t)<=1.5&&dist(e,hit)<hit.scale*.7)
   if(match)Object.assign(match,{source:'Rule + TCN',score:hit.score})
   else result.push(hit)
  }
  return result.sort((a,b)=>a.start-b.start)
 }
 return {scores,windows,detect,merge,regularize}
})()
if(typeof module!=='undefined')module.exports=MotionTCN
