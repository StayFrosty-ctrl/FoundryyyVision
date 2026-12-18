// Short local tracks only. No identity, motive or incident is inferred.
const SceneContext=(()=>{
 const dist=(p,q)=>Math.hypot(p.x-q.x,p.y-q.y)
 function* windows(frames){
  let history=[],last=-Infinity
  for(const frame of frames){
   if(frame.cut||Math.abs(frame.t-last-.5)>.18)history=[]
   last=frame.t
   const now=new Map()
   for(const b of frame.boxes){
    if(!Number.isInteger(b.trackId)||b.weak||!(b.y2>b.y&&b.x2>b.x))continue
    now.set(b.trackId,{x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,h:b.y2-b.y,label:b.label,b})
   }
   history.push({t:last,now})
   if(history.length>7)history.shift()
   if(history.length<7)continue
   const paths=[]
   for(const [id,p] of now){
    const a=history.map(f=>f.now.get(id))
    if(a.some(q=>!q||q.label!==p.label||Math.abs(Math.log(q.h/p.h))>.65))continue
    if(p.label!=='person'&&a.some((q,i)=>i&&Math.abs(Math.log((q.b.x2-q.b.x)/(a[i-1].b.x2-a[i-1].b.x)))>.38))continue
    const h=a[3].h
    const steps=a.slice(1).map((q,i)=>dist(q,a[i])/h)
    if(Math.max(...steps)>.94)continue
    const first=dist(a[0],a[3])/h,second=dist(a[3],a[6])/h,span=dist(a[0],a[6])/h
    const turn=(span**2-first**2-second**2)/Math.max(.01,2*first*second)
    const length=steps.reduce((x,y)=>x+y,0)
    const peers=history.map((f,i)=>Array.from(f.now.values()).filter(q=>q!==a[i]&&q.label==='person'&&dist(a[i],q)<1.1*h))
    const near=peers.map(r=>Math.min(r.length,3))
    const features=[first,second,span,length,turn*Math.min(1,first*3,second*3),Math.max(...steps),Math.abs(Math.log(a[6].h/a[0].h)),near[0],near[3],near[6]]
    // Suppress common displacement across independent tracks, e.g. a pan.
    const drift=a[6].x-a[0].x,rise=a[6].y-a[0].y
    let common=0
    if(Math.hypot(drift,rise)>.02)for(const [other,q] of now){
     const before=history[0].now.get(other)
     if(before&&id!==other&&Math.hypot(q.x-before.x-drift,q.y-before.y-rise)<.015)common++
    }
    if(common>=2)continue
    paths.push({id,a,steps,h,first,second,turn,span,length,features,near,peers,t:history[3].t,label:p.label})
   }
   for(const p of paths)yield p
   const people=paths.filter(p=>p.label==='person')
   for(let i=0;i<people.length;i++)for(let j=i+1;j<people.length;j++){
    const p=people[i],q=people[j],h=(p.h+q.h)/2
    const gaps=p.a.map((b,k)=>dist(b,q.a[k])/h)
    if(Math.min(...gaps)>1.3||Math.abs(Math.log(p.h/q.h))>.55)continue
    const features=[...gaps,Math.min(...gaps),Math.max(...gaps),Math.min(p.span,q.span),Math.max(p.span,q.span),
     Math.min(p.length,q.length),Math.max(p.length,q.length),Math.abs(Math.log(p.h/q.h)),Math.abs(p.a[3].y-q.a[3].y)/h,
     Math.abs(gaps[0]-gaps[6]),gaps[0]-gaps[3],gaps[6]-gaps[3]]
    yield {pair:[p.id,q.id],p,q,t:p.t,h,features,gaps}
   }
  }
 }
 function standard(x,m){
  return x.map((v,i)=>Math.max(-5,Math.min(5,(v-m.mean[i])/m.scale[i])))
 }
 function distance(x,m){
  const z=standard(x,m)
  let best=Infinity
  for(const c of m.centers){
   let d=0
   for(let i=0;i<c.length&&d<best;i++)d+=(z[i]-c[i])**2
   best=Math.min(d,best)
  }
  return best
 }
 // Calibrate a small recent-history reference independently for each clip and cut.
 function exceptional(p,history){
  const peers=history.filter(q=>p.t-q.t>=3)
  if(peers.length<24)return false
  const weights=[1,1,1,.6,.8,2,1,.18,.18,.18]
  const d=peers.map(q=>q.features.reduce((s,x,i)=>s+((x-p.features[i])*weights[i])**2,0)).sort((a,b)=>a-b)
  return d[3]>1.15
 }
 // A curved path needs two stable references throughout. A straight crossing
 // close to the pair can also sweep a large angle, so test lateral bend too.
 function arcs(frames){
  const hits=[],buf=[],recent=new Map()
  for(const f of frames){
   if(f.cut||buf.length&&Math.abs(f.t-buf.at(-1).t-.5)>.18){buf.length=0;recent.clear()}
   const now=new Map()
   for(const b of f.boxes){
    if(b.label!=='person'||b.weak||!Number.isInteger(b.trackId)||b.y2<=b.y)continue
    now.set(b.trackId,{x:(b.x2+b.x)/2,y:b.y2,h:b.y2-b.y})
   }
   buf.push({t:f.t,now})
   if(buf.length>13)buf.shift()
   if(buf.length<7||now.size<3)continue
   for(const n of [7,13]){
    if(buf.length<n)continue
    const section=buf.slice(-n),center=(n-1)/2
    const stable=[],moving=[]
    for(const [id,p] of now){
     const path=section.map(s=>s.now.get(id))
     if(path.some((q,i)=>!q||Math.abs(Math.log(q.h/p.h))>.38||i&&dist(q,path[i-1])>.82*p.h))continue
     const offset=Math.max(...path.map(q=>dist(q,p)))/p.h
     if(offset<.25)stable.push({id,p,path})
     else if(offset>.85&&f.t-(recent.get(id)??-Infinity)>5)moving.push({id,p,path})
    }
    for(const r of moving){
     const anchors=stable.filter(q=>dist(r.p,q.p)<2*r.p.h&&Math.abs(Math.log(q.p.h/r.p.h))<.4)
     match:for(let i=0;i<anchors.length;i++)for(let j=i+1;j<anchors.length;j++){
      const a=anchors[i],b=anchors[j],gap=dist(a.p,b.p)/r.p.h
      if(gap<.12||gap>.9)continue
      const v=r.path.map((q,k)=>({x:(q.x-(a.path[k].x+b.path[k].x)/2)/q.h,y:(q.y-(a.path[k].y+b.path[k].y)/2)/q.h}))
      if(v.some(q=>Math.hypot(q.x,q.y)<.33||Math.hypot(q.x,q.y)>2.15))continue
      const angles=v.slice(1).map((q,k)=>Math.atan2(q.y*v[k].x-q.x*v[k].y,q.x*v[k].x+q.y*v[k].y))
      const sweep=Math.abs(angles.reduce((x,y)=>x+y,0))
      if(sweep<2.25||sweep<.82*angles.reduce((x,y)=>x+Math.abs(y),0)||angles.some(a=>Math.abs(a)>1.25))continue
      const u=v[0],w=v.at(-1),mid=v[center]
      const bend=Math.abs((w.x-u.x)*(mid.y-u.y)-(w.y-u.y)*(mid.x-u.x))/Math.max(.1,dist(w,u))
      if(bend<.36)continue
      const t=section[center].t,p=r.path[center]
      hits.push({id:'arc-'+r.id+'-'+t,t,kind:'arc',title:'Curved path around a pair',reason:'A track curves around two relatively stationary people. Check the path in the video.',start:section[0].t,end:f.t,trackId:r.id,context:true,priority:3,x:p.x,y:p.y-p.h/2,scale:p.h,verified:false})
      recent.set(r.id,f.t);break match
     }
    }
   }
  }
  return hits
 }
 function detect(frames,model){
  const found=arcs(frames),recent=new Map(),reference=[]
  function add(p,tag,title,reason,priority,anchor=p.a?.[3]){
   const object=!p.pair&&p.label!=='person'
   const key=tag+'-'+(p.pair?p.pair.slice().sort().join('-'):p.id)
   if(p.t-(recent.get(key)??-Infinity)<4)return
   recent.set(key,p.t)
   found.push({id:key+'-'+p.t,title,reason,priority,context:true,kind:object?'object':tag,
    label:p.label,t:p.t,start:p.t-1.5,end:p.t+1.5,scale:p.h,x:anchor.x,y:anchor.y,
    trackId:p.id,pair:p.pair,box:object?anchor.b:undefined,verified:false})
  }
  let reset=0
  const cuts=frames.filter(f=>f.cut).map(f=>f.t)
  for(const p of windows(frames)){
   while(reset<cuts.length&&cuts[reset]<=p.t){reset++;reference.length=0;recent.clear()}
   if(p.pair){
    const {gaps:g,p:a,q:b}=p
    const delta=Math.min(g[0],g[6])-g[3]
    const anchor={x:(a.a[3].x+b.a[3].x)/2,y:(a.a[3].y+b.a[3].y)/2}
    if(g[3]<.65&&delta>.32&&Math.max(a.span,b.span)>.65)
     add(p,'briefPass','Brief close pass','Two paths converge and separate within three seconds. Check for contact.',2,anchor)

    continue
   }
   const {first,second,span,steps,near,turn}=p
   const person=p.label==='person'
   const reversal=turn<-.65&&Math.min(first,second)>.37
   if(!person){
    const rest=Math.max(steps[0],steps[5])<.045&&Math.max(steps[2],steps[3])>.22
    if(rest&&span>.6&&Math.max(steps[0]+steps[1],steps[4]+steps[5])<.105)
     add(p,'relocated',p.label+' · position changed','The tracked object was steady before and after a change of position. Check camera motion.',3)
    else if(reversal&&steps.filter(d=>d>.11).length>=4)add(p,'reverse',p.label+' · reversed course','The tracked object changed direction sharply.',2)
    else if(/^(bag|backpack|handbag|suitcase|package|box|parcel|laptop|umbrella)$/i.test(p.label)&&
     near[0]&&near[1]&&near[2]&&!near[4]&&!near[5]&&!near[6]&&Math.max(...steps)<.08)
     add(p,'apart',p.label+' · nearby person no longer seen','The item remains visible with no nearby person detected. Check for occlusion.',2)
    continue
   }
   const rare=p.length>.75&&(model?.path?distance(p.features,model.path)>model.path.cut:exceptional(p,reference))
   reference.push({t:p.t,features:p.features})
   if(reference.length>128)reference.shift()
   if(reversal){
    const group=near.filter(v=>v>=2).length>=2
    add(p,'route',group?'Double-back near a group':'Direction reversal','The same short track reverses with substantial travel on both sides.',group?3:2)
   }else if(rare&&
    (span<p.length*.72||Math.min(first,second)<.15||Math.max(...near)-Math.min(...near)>=2)){
    add(p,'unusualPath','Unusual path','The track differs from common movement in the reference samples. Check its shape and nearby activity.',1)
   }
  }
  // Limit overlapping explanations and repeated alerts on the same subject.
  const kept=[]
  for(const e of found.sort((a,b)=>b.priority-a.priority||a.t-b.t)){
   if(kept.some(k=>Math.abs(e.t-k.t)<2.5&&e.kind===k.kind&&
    (e.kind!=='object'||e.trackId===k.trackId)&&dist(k,e)<Math.max(k.scale,e.scale)))continue
   kept.push(e)
  }
  return kept.sort((a,b)=>a.t-b.t)
 }
 return {windows,detect,distance}
})()
if(typeof module!=='undefined')module.exports=SceneContext

// Read the temporal head as independent evidence. Never change a prior decision.
function actionEvidence(r){
 const a=r.temporal_action
 if(!a||a.verified!==false||typeof a.review!=='boolean'||!Number.isFinite(a.margin)||a.margin<0||a.margin>1||
   !['handshake','hug','kick','point','punch','push','high five','kiss','other'].includes(a.label))return ''
 return a.review&&a.label!=='other'?a.label:'abstain'
}
function signalTracks(raw,linked){
 if(!Array.isArray(raw?.detections)||raw.detections.length>200000)return linked
 const frames=[]
 let last=-1
 for(const row of raw.detections){
  if(!Array.isArray(row)||!Number.isFinite(row[0])||row[0]<0||row[0]<=last||row[0]>raw.duration+.1||!Array.isArray(row[1]))return linked
  last=row[0]
  const boxes=[]
  for(const tag of row[1].slice(0,40)){
   if(!Array.isArray(tag))continue
   const [label,x,y,x2,y2,score]=tag
   if(typeof label!=='string'||label.length>40||![x,y,x2,y2,score].every(v=>Number.isFinite(v)&&v>=0&&v<=1)||x2<=x||y2<=y)continue
   if(score>=.45)boxes.push({label,x,y,x2,y2,score})
  }
  frames.push({t:last,boxes})
 }
 return frames.length?byteTrack(MotionTCN.regularize(frames)):linked
}
function sceneSignals(raw,linked){
 const tracks=raw?.tracks?.length?importTracks(raw,raw.duration):null
 if(!tracks)return SceneContext.detect(linked)
 const people=SceneContext.detect(MotionTCN.regularize(tracks))
 return people.concat(SceneContext.detect(linked).filter(e=>e.kind==='object')).sort((a,b)=>a.t-b.t)
}
function signalQuery(q,s){
 const named=q.match(/\b(car|truck|bus|bicycle|suitcase|backpack|package|laptop|umbrella|handbag|bag|bin|box|parcel|chair)\b/)?.[1]
 const object=named||/object|relocat|vehicle|left behind/.test(q)
 const generic=/interesting|worth (review|watch)|unusual|stand.?out|stood out|notable/.test(q)
 if(!object&&!generic)return null
 if(object&&!/mov|relocat|revers|left behind|change/.test(q))return null
 const matches=s.signals.filter(e=>!object||e.kind==='object'&&(!named||e.label.toLowerCase().includes(named))&&
   (!/vehicle/.test(q)||['car','bus','motorcycle','truck'].includes(e.label))&&
   (!/revers/.test(q)||e.id.startsWith('reverse'))&&(!/left behind/.test(q)||e.id.startsWith('apart'))&&
   (!/mov|relocat/.test(q)||!e.id.startsWith('apart')))
 if(!object){
  matches.push(...s.pairReview,...s.gestures.filter(e=>e.salient),...s.contacts)
  matches.sort((a,b)=>a.t-b.t)
 }
 if(!matches.length)return object?{answer:'No matching tracked change was flagged. Missing tracks can hide movement.'}:null
 return {t:matches[0].t,answer:'Review '+matches.slice(0,6).map(e=>(e.title||'possible contact').toLowerCase()+' at '+e.t.toFixed(1)+'s').join(', ')+'. '+(matches[0].reason||'Check the highlighted footage.')}
}
