// Three temporal bins. Keep missing evidence separate from large wrist gaps.
function poseFeatures(frames,event){
 const bins=[[],[],[]]
 for(const f of frames){
  const i=Math.round((f.t-event.t)*2)+1
  if(!bins[i])continue
  const people=event.pair.map(id=>f.boxes.find(b=>b.trackId===id&&b.pose))
  if(people.some(p=>!p))continue
  const [a,b]=people,h=Math.min(a.y2-a.y,b.y2-b.y)
  const hands=p=>p.pose.slice(9,11).filter(w=>w[2]>.3)
  const gap=Math.min(1,...hands(a).flatMap(u=>hands(b).map(v=>Math.hypot(u[0]-v[0],u[1]-v[1])/h)))
  const reach=p=>Math.max(0,...hands(p).map(w=>Math.abs(w[0]-(p.pose[5][0]+p.pose[6][0])/2)/h))
  bins[i]=[1,gap,Math.min(reach(a),reach(b)),Math.max(reach(a),reach(b)),
   Math.abs(a.pose[5][1]-b.pose[5][1])/h,Math.abs(a.x+a.x2-b.x-b.x2)/2/h]
 }
 return bins.flatMap(row=>row.length?row:[0,0,0,0,0,0])
}
function rankPose(frames,events,weights){
 for(const e of events){
  e.baselinePriority=e.steady===true
  e.poseFeatures=poseFeatures(frames,e)
  if(weights){
   e.priorityScore=e.poseFeatures.reduce((s,v,i)=>s+v*weights[i+1],weights[0])
   e.steady=e.priorityScore>=.5
  }
 }
 return events
}
if(typeof module!=='undefined')module.exports=rankPose
