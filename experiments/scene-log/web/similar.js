// Compare unlabelled three-second tracks, never the title or review decision.
function relatedPaths(frames,event){
 const distance=(p,q)=>Math.hypot(p.x-q.x,p.y-q.y)
 const point=w=>w.pair?{x:(w.p.a[3].x+w.q.a[3].x)/2,y:(w.p.a[3].y+w.q.a[3].y)/2}:w.a[3]
 const objects=event.kind==='object'
 const paired=['handshake','contact','transferReview','reach','wrists','separation'].includes(event.kind)
 if(!frames?.length||!Number.isFinite(event.x)||!Number.isFinite(event.y))return []
 const items=[]
 let ref,closest=Infinity
 for(const w of SceneContext.windows(frames)){
  if(!!w.pair!==paired||(!paired&&(w.label!=='person')!==objects))continue
  if(!paired&&w.length<.16)continue
  const center=point(w),dt=Math.abs(w.t-event.t)
  const offset=distance(center,event)/w.h
  if(dt<=.65&&offset<.9&&dt+offset<closest){ref=w;closest=dt+offset}
  items.push(w)
 }
 if(!ref)return []
 const ranked=[]
 for(const w of items){
  if(Math.abs(w.t-ref.t)<3||w.label!==ref.label)continue
  const delta=Math.sqrt(w.features.reduce((s,v,i)=>s+(v-ref.features[i])**2,0)/w.features.length)
  if(delta>.48)continue
  ranked.push({w,delta})
 }
 ranked.sort((a,b)=>a.delta-b.delta)
 const hits=[]
 for(const {w} of ranked){
  if(hits.some(e=>Math.abs(e.t-w.t)<3))continue
  const title=paired?'Similar pair movement':objects?'Similar '+w.label+' movement':'Similar path'
  hits.push({...point(w),t:w.t,title,id:'related-'+w.t,kind:'similar',context:true,reason:'Motion match only · check the video',pair:w.pair,trackId:w.id,scale:w.h})
  if(hits.length===3)break
 }
 return hits
}
if(typeof module!=='undefined')module.exports=relatedPaths
