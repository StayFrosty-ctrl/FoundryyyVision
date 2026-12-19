// Interpolate only between observations of the SAME local track, never over
// a cut, a merge with a competing track, or a long break. No action uses a
// predicted box to establish contact or possession.
function continuousTracks(frames,cadence,maxGap=.45){
 if(!(cadence>0&&cadence<=.25))return frames
 const out=frames.map(f=>({...f,boxes:f.boxes.slice()})),seen=new Map()
 for(let i=0;i<frames.length;i++){
  const frame=frames[i]
  if(frame.cut||i&&Math.abs(frame.t-frames[i-1].t-cadence)>cadence*.35)seen.clear()
  for(const b of frame.boxes){
   const id=b.trackId
   if(!Number.isSafeInteger(id))continue
   const prev=seen.get(id)
   seen.set(id,{i,b})
   if(!prev||i===prev.i+1||frame.t-frames[prev.i].t-cadence>maxGap+1e-5)continue
   const a=prev.b,h=a.y2-a.y
   if(a.label!==b.label||a.weak||b.weak||a.estimated||b.estimated||
     !(h>.01)||Math.abs(Math.log((b.y2-b.y)/h))>.25||
     Math.hypot(b.x-a.x,b.y-a.y)>h*.8)continue
   const bridge=[]
   for(let j=prev.i+1;j<i;j++){
    const t=(frames[j].t-frames[prev.i].t)/(frame.t-frames[prev.i].t)
    const box={label:b.label,trackId:id,weak:true,estimated:true}
    for(const key of ['x','x2','y','y2'])box[key]=a[key]*(1-t)+b[key]*t
    const collision=out[j].boxes.some(o=>o.label===b.label&&
      Math.hypot((box.x+box.x2-o.x-o.x2)/2,(box.y+box.y2-o.y-o.y2)/2)<.32*h)
    if(collision)break
    bridge.push(box)
   }
   if(bridge.length===i-prev.i-1)bridge.forEach((box,k)=>out[prev.i+k+1].boxes.push(box))
  }
  for(const [id,last] of seen)if(frame.t-frames[last.i].t>maxGap+cadence+.001)seen.delete(id)
 }
 return out
}
if(typeof module!=='undefined')module.exports=continuousTracks
