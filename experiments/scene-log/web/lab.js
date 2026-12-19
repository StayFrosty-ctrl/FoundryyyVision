'use strict'
const el=id=>document.getElementById(id)
const put=(id,s)=>el(id).textContent=s
function node(tag,s){
 const item=document.createElement(tag)
 item.textContent=s
 return item
}
const pct=v=>(100*v).toFixed(1)+'%'
const dollars=v=>'$'+v.toFixed(2)
function table(id,headers,rows){
 const grid=document.createElement('table')
 for(const [tag,items] of [['thead',[headers]],['tbody',rows]]){
  const part=document.createElement(tag)
  for(const row of items){
   const line=document.createElement('tr')
   for(const s of row)line.append(node(tag==='thead'?'th':'td',s))
   part.append(line)
  }
  grid.append(part)
 }
 el(id).replaceChildren(grid)
}
function showLab(data){
 const {campus,scans,repeat,cost}=data
 const names=['VideoMAE','V-JEPA 2','Combined features','VideoMAE adapter','Qwen · square','Qwen · five crops']
 const {activity:a,typed:t}=scans[1]
 put('found',a.hits+' / '+a.events)
 put('recall',pct(a.hits/a.events)+' recall')
 put('typed',t.hits+' / '+t.events)
 put('f1',pct(t.f1)+' action F1')
 put('extra',a.alerts-a.hits+' / '+a.alerts)
 put('precision',pct(a.hits/a.alerts)+' event precision')
 const prior=cost.prior.reduce((a,b)=>a+b,0)
 put('cost',dollars(prior+cost.current))
 put('billing',cost.hardware+' · '+dollars(cost.current)+' this run at '+dollars(cost.gpu_hourly_total)+'/hour plus storage. Earlier runs cost '+dollars(prior)+'. '+cost.source+'.')
 table('scanTable',['Scan','Located','Correct label','Alerts','Action F1'],scans.map(({typed:t,activity:a},i)=>[i?'Combined':'First pass',a.hits+' / '+a.events,t.hits,t.alerts,pct(t.f1)]))
 put('variance','Repeating the first pass with '+repeat.n+' seeds yielded a mean action F1 of '+pct(repeat.mean)+' (range '+pct(repeat.low)+' to '+pct(repeat.high)+'). We have not repeated the combined scan across seeds.')
 table('pairTable',['Reviewer','UT · 108','Oxford · 120'],data.metrics.map(([x,y],i)=>[names[i],x+' · '+pct(x/108),y===undefined?'—':y+' · '+pct(y/120)]))
 function dataset(id){
  const d=data.clips[id],n=d.counts.test
  for(const k of ['hmdb','ucf'])el(k).setAttribute('aria-pressed',String(id===k))
  put('partition',d.classes+' classes · '+d.counts.train+' training clips · '+d.counts.val+' validation clips · '+n+' test clips')
  const chart=el('chart')
  chart.replaceChildren()
  for(const [v,title] of Object.entries({clean:'Original',small:'Low resolution',obstruct:'Moving obstruction',blur:'Blur and dimming',reverse:'Reverse playback',crop:'Center crop'})){
   const block=node('div',title)
   for(const k of ['kin','alt','qwen']){
    if(v!=='clean'&&k==='qwen')continue
    const val=(k==='qwen'?d.qwen:d[k][v])/n
    const row=node('div',''),meter=node('meter',pct(val))
    meter.value=val
    meter.className=k
    meter.setAttribute('aria-label',title+' · '+({kin:'VideoMAE',alt:'V-JEPA 2',qwen:'Qwen'})[k])
    row.append(meter,node('span',pct(val)))
    block.append(row)
   }
   chart.append(block)
  }
  const gate=d.gate
  put('gate','The VideoMAE classifier still guessed the source label for '+gate.still.matches_source+' frozen clips. A separate motion check rejected '+(2*n-gate.still.accepted-gate.stabilizedStill.accepted)+' of '+(2*n)+' simulated stills and pans. It also rejected '+(n-gate.clean.accepted)+' real clips.')
  put('search','For '+pct(d.retrieval.five/n)+' of test clips, at least one of the five nearest training clips shared the action label. This offline test uses video features. The player compares local tracks.')
 }
 el('hmdb').onclick=()=>dataset('hmdb')
 el('ucf').onclick=()=>dataset('ucf')
 dataset('hmdb')
 const movie=el('movie')
 let index=-1,end=null
 function show(i){
  if(index===i)return
  index=i
  const r=campus[i]
  put('at',r.t.toFixed(1)+' seconds')
  put('count',(i+1)+' of '+campus.length)
  el('votes').replaceChildren()
  r.labels.forEach((s,j)=>{
   const line=node('div',''),value=node('b',s)
   if(s==='other'||s==='abstained')value.className='muted'
   line.append(node('span',names[j]),value)
   el('votes').append(line)
  })
  put('crops',r.votes.map((v,i)=>[1.5,3,2,4,1][i]+'s · '+v).join(' / '))
  const closest=data.captions.reduce((a,b)=>Math.abs(b.start+2-r.t)<Math.abs(a.start+2-r.t)?b:a)
  put('caption',closest.start+'–'+closest.end.toFixed(1)+'s · '+closest.text)
  el('prev').disabled=i===0
  el('next').disabled=i===campus.length-1
  Array.from(el('rail').children).forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)))
 }
 function nearest(time){
  return campus.reduce((best,r,i)=>Math.abs(r.t-time)<Math.abs(campus[best].t-time)?i:best,0)
 }
 function go(i){
  end=null
  movie.pause()
  show(i)
  movie.currentTime=campus[i].t
 }
 campus.forEach((r,i)=>{
  const b=node('button','')
  b.title='Proposal at '+r.t.toFixed(1)+'s'
  b.setAttribute('aria-label',b.title)
  b.onclick=()=>go(i)
  el('rail').append(b)
 })
 el('prev').onclick=()=>go(Math.max(index-1,0))
 el('next').onclick=()=>go(Math.min(index+1,campus.length-1))
 el('first').onclick=()=>go(nearest(4))
 el('second').onclick=()=>go(nearest(17.3))
 el('replay').onclick=()=>{
  const start=Math.max(0,Math.min(campus[index].t-1.5,movie.duration-3))
  end=start+3
  movie.currentTime=start
  movie.play().catch(()=>{end=null})
 }
 movie.ontimeupdate=()=>{
  if(end!==null){
   if(movie.currentTime>=end){movie.pause();end=null}
  }else show(nearest(movie.currentTime))
 }
 movie.onpause=()=>{end=null}
 el('loading').hidden=true
 el('body').hidden=false
 const init=()=>go(nearest(17.3))
 if(movie.readyState) init()
 else {show(nearest(17.3));movie.onloadedmetadata=init}
}
fetch('lab-data.json').then(r=>r.json()).then(showLab).catch(()=>put('loading','The saved audit could not load. Reload this page to try again.'))
