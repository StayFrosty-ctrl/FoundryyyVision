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
   if(p.estimated||u>0&&q.estimated){box.estimated=true;box.weak=true}
   for(const key of ['x','y','x2','y2'])box[key]+=u*(q[key]-p[key])
   return [box]
  })
 }
 function nearby(e){
  if(!e||e.kind==='object'||!Number.isFinite(e.x))return []
  const d=b=>Math.hypot((b.x+b.x2)/2-e.x,(b.y+b.y2)/2-e.y)
  return at(e.t).filter(b=>b.label==='person'&&!b.weak&&d(b)<Math.min(.18,.82*(b.y2-b.y)))
   .sort((a,b)=>d(a)-d(b)).slice(0,['handshake','wrists','reach','proximity','transferReview','contact'].includes(e.kind)?2:1)
   .map(b=>b.trackId)
 }
 return {at,nearby}
}
if(typeof module!=='undefined')module.exports=playbackTracks

// Display only. Bridge bounded occlusions of an existing ID, never invent an
// identity, extend a track, or use these positions as evidence of contact.
function cuePosition(tracks,id,t){
 const get=at=>tracks.at(at).find(b=>b.trackId===id&&!b.weak&&b.label==='person')
 const exact=get(t)
 if(exact)return exact
 let a,b
 for(let i=1;i<=6;i++){
  const p=get(t-i/10),q=get(t+i/10)
  if(!a&&p)a={p,i}
  if(!b&&q)b={p:q,i}
 }
 if(!a||!b||a.i+b.i>7)return null
 const h=a.p.y2-a.p.y
 if(Math.hypot(a.p.x-b.p.x,a.p.y-b.p.y)>h*.75||Math.abs(b.p.y2-b.p.y-h)>h*.3)return null
 const result={trackId:id,estimated:true}
 for(const k of ['x','y','x2','y2'])result[k]=a.p[k]+(b.p[k]-a.p[k])*a.i/(a.i+b.i)
 return result
}

// Promote a close pass coinciding with a brief reach to contact review.
// One arm is enough for a review, never enough to verify a handshake.
function contactWindows(candidates,arms,frames){
 const result=[]
 for(const e of candidates){
  if(e.kind!=='separation')continue
  const t=e.t??e.start
  const match=arms.find(a=>a.kind==='reach'&&a.n>=3&&Math.abs(t-a.t)<=.55&&
   Math.hypot(a.x-e.x,a.y-e.y)<Math.min(.12,a.scale*.65))
  if(!match||result.some(r=>Math.abs(r.t-match.t)<.5&&Math.hypot(r.x-match.x,r.y-match.y)<.1))continue
  // Reject obvious perspective crossings when both sets of feet are visible.
  const frame=frames.find(f=>Math.abs(f.t-t)<.26)
  const distance=b=>Math.hypot((b.x+b.x2)/2-e.x,(b.y+b.y2)/2-e.y)
  const pair=(frame?.boxes||[]).filter(b=>b.label==='person'&&distance(b)<match.scale*.65)
   .sort((a,b)=>distance(a)-distance(b)).slice(0,2)
  if(pair.length===2&&Math.abs(pair[0].y2-pair[1].y2)>match.scale*.2)continue
  result.push({...match,kind:'contact',source:'Close pass + reach',title:'Possible contact',id:'contact-'+match.t+'-'+match.x})
 }
 return result
}
