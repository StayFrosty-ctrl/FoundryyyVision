// Pixel positions are normalized to the source image, independent of viewport and zoom.
function playbackTracks(frames, cadence, cache=byteTrack(frames,cadence)){
 const at=t=>{
  let l=0,r=cache.length
  while(l<r){const k=(l+r)>>1;if(cache[k].t<=t)l=k+1;else r=k}
  const a=cache[l-1],b=cache[l]
  if(!a||t-a.t>cadence*1.35)return []
  if(!b||b.cut||b.t-a.t>1.5*cadence)return t-a.t<cadence*.65?a.boxes:[]
  const u=(t-a.t)/(b.t-a.t)
  return a.boxes.flatMap(p=>{
   const q=b.boxes.find(x=>x.trackId===p.trackId)
   if(!q)return u<.5?[p]:[]
   const box={...p}
   for(const key of ['x','y','x2','y2'])box[key]+=u*(q[key]-p[key])
   return [box]
  })
 }
 function nearby(e){
  if(!e||e.kind==='object'||!Number.isFinite(e.x))return []
  const d=b=>Math.hypot((b.x+b.x2)/2-e.x,(b.y+b.y2)/2-e.y)
  return at(e.t).filter(b=>b.label==='person'&&!b.weak&&d(b)<Math.min(.18,.82*(b.y2-b.y)))
   .sort((a,b)=>d(a)-d(b)).slice(0,['handshake','wrists','reach','proximity','transferReview'].includes(e.kind)?2:1)
   .map(b=>b.trackId)
 }
 return {at,nearby}
}
if(typeof module!=='undefined')module.exports=playbackTracks
