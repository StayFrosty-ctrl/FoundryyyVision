// Timeline is reconstructed from media time so replay does not inflate counts.
function summarize(samples,zone,limit,kind){
 const entries=[],runs=new Map()
 let prev=null
 for(const s of [...samples.values()].sort((a,b)=>a.t-b.t)){
  const hits=new Set(),inside=new Set()
  for(const b of s.boxes){
   hits.add(b.label)
   const x=(b.x+b.x2)/2,y=b.y2
   if(zone&&x>=zone.x&&x<=zone.x2&&y>=zone.y&&y<=zone.y2&&
     (kind==='any'||kind===b.label||kind==='vehicle'&&['truck','car','bus','motorcycle'].includes(b.label)))
     inside.add(b.label)
  }
  const keys=[...hits,...[...inside].map(k=>'zone '+k)]
  for(const [key,r] of runs){
   if(s.t-r.end>1.5||(!keys.includes(key)&&r.alert))runs.delete(key)
  }
  for(const key of keys){
   if(!runs.has(key)){
    const event={label:key.replace(/^zone /,''),start:s.t,end:s.t,n:0,alert:key.startsWith('zone ')}
    entries.push(event);runs.set(key,event)
   }
   const r=runs.get(key);r.end=s.t;r.n++
  }
  if(prev&&s.t-prev.t<=1.5&&s.cut)entries.push({label:'View change',start:s.t,end:s.t,n:1,cut:true})
  prev=s
 }
 return entries.filter(e=>e.cut||e.n>=2&&(!e.alert||e.end-e.start>=limit))
}
if(typeof module!=='undefined')module.exports=summarize
