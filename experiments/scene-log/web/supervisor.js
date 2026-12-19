// Review is a separate output. No human note or model experiment changes the
// original detector evidence. Times and IDs are always local to one recording.
function reviewPlan(report,signals=[]){
 const frames=report.tracks||[],duration=report.duration
 const eligible=r=>[r.t,r.x,r.y,r.scale].every(Number.isFinite)&&r.t>=0&&r.t<=duration&&
  r.x>=0&&r.x<=1&&r.y>=0&&r.y<=1&&r.scale>0&&r.scale<=1
 const plan=[]
 const actions=new Set(['kick','punch','push','point','hug','kiss','high five','handshake'])
 function add(row,title,reason,priority,kind){
  if(!eligible(row))return
  const {t,x,y,scale}=row
  const ids=row.pair||[row.trackId]
  const pair=Array.isArray(ids)&&ids.length<=2&&ids.every(k=>Number.isSafeInteger(k)&&k>=0)?ids:[]
  plan.push({id:[kind,t,...pair,x,y].join('/'),t,x,y,scale,pair,title,priority,kind,reason,gap:Number.isFinite(row.gap)?row.gap:1,
   start:Math.max(0,t-1.5),end:Math.min(duration,t+1.5),verified:false})
 }
 function approach(r){
  if(!Array.isArray(r.pair)||r.pair.length!==2||!Number.isFinite(r.gap)||r.gap>.13)return false
  let before=0,after=0,near=Infinity
  let lo=0,hi=frames.length
  while(lo<hi){const mid=(lo+hi)>>1;if(frames[mid][0]<r.t-1.4)lo=mid+1;else hi=mid}
  for(let i=lo;i<frames.length;i++){
   const [t,boxes]=frames[i],dt=t-r.t
   if(dt>1.4)break
   const [a,b]=r.pair.map(id=>boxes.find(p=>p[0]===id&&p[5]>=.45))
   if(!a||!b)continue
   const h=Math.max(.01,a[4]-a[2],b[4]-b[2])
   const d=Math.hypot(a[1]+a[3]-b[1]-b[3],a[2]+a[4]-b[2]-b[4])/(2*h)
   if(dt<-.3)before=Math.max(before,d)
   if(dt>.3)after=Math.max(after,d)
   if(Math.abs(dt)<.2)near=Math.min(near,d)
  }
  return Math.min(before,after)>near+.24
 }
 for(const r of report.candidates){
  if(!eligible(r))continue
  const checks=r.checks||r.secondary
  const votes=Array.isArray(checks)&&checks.length===3?checks.filter(x=>x==='A').length:0
  const voteText=votes+' of 3 alternate views favor a handshake.'
  const primary=actions.has(r.answer)?r.answer:'no clear action'
  const panel=[r.pair_heads?.pair,r.pair_heads?.['alt-pair'],r.pair_heads?.joint,r.neural]
  const disagreement=panel.every(p=>p?.verified===false&&(p.label==='other'||actions.has(p.label)))&&
    panel.filter(p=>p.label===panel[0].label).length<3
  if(r.answer==='handshake'||votes>=2){
   const conflict=r.answer!=='handshake'||votes<2
   add(r,conflict?'Check conflicting contact':'Possible handshake',
    'Primary view · '+primary+'. '+voteText+(approach(r)?' Tracks converge and separate.':''),conflict?4:3,'pair')
  }else if(actions.has(r.answer)){
   add(r,'Check possible '+r.answer,'Primary view only. Check the action before assigning a label.',2,'pair')
  }else if(approach(r)){
   add(r,'Brief encounter','Tracks converge and separate around a small wrist gap. Contact is uncertain.',2,'pair')
  }else if(disagreement){
   add(r,'Model disagreement','The closest action labels differ across the pair classifiers. Some scores may be below threshold.',1,'pair')
  }
 }
 for(const r of report.gestures||[])if(r.salient)
  add({...r,pair:[r.trackId]},r.peaks?.length>1?'Repeated arm spread':'Arm spread','Pose change on a slow-moving track.',2,'gesture')
 for(const r of report.transfers||[])
  add({...r,pair:[r.from_id,r.to_id]},'Possible holder change','Check the same item before, during and after contact.',4,'object')
 for(const r of signals){
  if(['route','arc','briefPass','object','unusualPath'].includes(r.kind)){
   add(r,r.title,r.reason,r.priority||1,r.kind)
  }
 }
 // Do not merge two adjacent pairs merely because the crops overlap.
 const out=[]
 for(const r of plan.sort((a,b)=>b.priority-a.priority||a.gap-b.gap||a.t-b.t)){
  if(r.kind==='pair'&&out.some(q=>q.kind===r.kind&&q.pair.length===2&&
     q.pair.every(id=>r.pair.includes(id))&&Math.abs(q.t-r.t)<1.5))continue
  out.push(r)
 }
 return out
}
// Re-evaluate exported corrections against new proposals on the same recording.
// Only evaluate localization here. Candidate labels are independently fallible.
function compareCorrections(cases,report,signals=[]){
 if(!Array.isArray(cases)||cases.some(c=>c.schema!=='review-example-v1'||
  !/^[a-f0-9]{64}$/.test(c.video_sha256)||c.video_sha256!==report.video_sha256||
  !c.proposal||![c.proposal.t,c.proposal.x,c.proposal.y,c.proposal.scale].every(Number.isFinite)))throw Error('Different recording or invalid example')
 const plan=reviewPlan(report,signals),used=new Set()
 const results=[]
 for(const c of cases.filter(c=>c.useForTest===true&&c.outcome!=='uncertain').sort((a,b)=>Number(a.outcome==='dismiss')-Number(b.outcome==='dismiss'))){
  const r=c.proposal
  const candidates=plan.filter(e=>!used.has(e)&&Math.abs(e.t-r.t)<=.5&&
   Math.hypot(r.x-e.x,r.y-e.y)<=.45*Math.min(e.scale,r.scale)&&e.kind===r.kind)
  const match=candidates.sort((a,b)=>Math.abs(a.t-r.t)-Math.abs(b.t-r.t))[0]
  if(match)used.add(match)
  results.push({t:r.t,expected:c.outcome,locationFound:!!match,pass:!!match!==(c.outcome==='dismiss')})
 }
 return results
}
if(typeof module!=='undefined')module.exports={reviewPlan,compareCorrections}
