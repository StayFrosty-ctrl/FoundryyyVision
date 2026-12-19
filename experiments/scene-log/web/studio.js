// Presentation only. Sample annotations never enter model inputs.
studio=(()=>{
 const names={armsOpen:'Arms spread',return:'Double-back',approach:'Approach to pair',separation:'Close pass',wrists:'Wrist proximity',reach:'Mutual reach',handshake:'Handshake',sizePeak:'Size change',proximity:'Close encounter'}
 const run=pairEvents(sampleReview,sampleReview.video_sha256,sampleReview.duration)
 const sample=[

  ['roll',3.25,.541,.412,.078,'Narrow white item','object',true],
  ['sheet',4.1,.737,.504,.083,'White sheet','object',true],
  ['approach',6.25,.514,.38,.23,'Approach to pair','approach'],
  ['turn',7.75,.356,.36,.19,'Double-back','return'],
  ['wrists',7.9,.526,.36,.16,'Hand gesture','wrists'],
  ['second',14.75,.55,.39,.24,'Approach to pair','approach'],
  ['clasp',17.2,.59,.451,.16,'Second handshake','handshake',true]
 ].map(([thumb,t,x,y,scale,title,kind,marked])=>({thumb,t,x,y,scale,title,kind,marked,id:thumb}))
 for(const e of run)sample.push({...e,thumb:'handshake',title:'Handshake',marked:true,reviewedSample:true})
 for(const note of sample.filter(s=>s.kind==='handshake')){
  const r=demoPairs.find(p=>Math.abs(p.t-note.t)<.45&&Math.hypot(p.x-note.x,p.y-note.y)<.065)
  note.pair=r?.pair
 }
 const previews=new Map()
 let cues=[],cuesOn=true,activeCue=null
 $('cueToggle').onclick=()=>{
  cuesOn=!cuesOn
  $('cueToggle').setAttribute('aria-pressed',cuesOn)
  paint()
 }
 let currentRow=null,shownRows=[]
 function cover(e){
  if(!currentURL||!previews.size)return
  const target=Math.round(e.t*2)
  for(const k of [target,target-1,target+1]){
   const thumb=previews.get(k)
   if(thumb&&Math.abs(thumb.t-e.t)<.39)return thumb.src
  }
 }
 function rowAt(t){
  const next=shownRows.find(row=>Math.abs(row.t-t)<.25)
  if(currentRow===next)return
  if(currentRow)currentRow.b.classList.toggle('atTime',false)
  if(next)next.b.classList.toggle('atTime',true)
  currentRow=next
 }
 const color=e=>e.kind==='object'?'var(--gold)':e.marked?'var(--mint)':'var(--accent)'
 const label=e=>e.context?e.reason:e.kind==='raw'?e.detail:e.kind==='armsOpen'&&!e.marked?(e.salient?'Pose · review':'Moving track · check swing'):e.reviewedSample?'Qwen + human review':e.conflict?'Checks disagree · check contact':Number.isInteger(e.votes)?e.votes+' of 3 views suggest a handshake':e.source==='Pair review'?'GPU · review':e.marked?(e.thumb?'Reviewed sample':'Marked'):e.kind==='object'?'Possible object':'For review'
 let clearedAt=null,selected=null,tab='All',zoomed=false,marking=false,moments=[],signature='',active='',serial=0
 const dense=playbackTracks([],reportCadence(sampleMotion),importTracks(sampleMotion,sampleMotion.duration))
 let playbackTime=0,linked=null,previousCache=null
 function tracks(){
  if(gpuTracks)return gpuTracks
  if(!currentURL&&engineName==='nano'&&!modelFiles.pose)return dense
  if(!linked||previousCache!==motionCache){
   previousCache=motionCache
   linked=playbackTracks([], .5, motionCache?.linked||[])
  }
  return linked
 }
 function tracked(time=v.paused?v.currentTime:playbackTime){
  if(v.seeking||scanning)return []
  const result=(displayTracks||tracks()).at(time)
  if(gpuTracks)return result.concat((Math.abs(time-boxTime)<.18?boxes:[]).filter(b=>b.label!=='person'))
  if(!currentURL&&engineName==='nano'&&!modelFiles.pose)return [...result,...boxes.filter(b=>Math.abs(time-boxTime)<.18&&b.label!=='person')]
  if(!result.length&&Math.abs(time-boxTime)<.18)return boxes
  return result
 }
 const stamp=t=>time(Math.round(t*10)/10)+'.'+Math.round(t*10)%10
 function gather(s){
  const rows=[...(s.temporal||[]),...promptRows,...(s.contacts||[]).map(e=>({...e,hit:e})),...(s.pairReview||[]).map(e=>({...e,hit:e}))]
  for(const e of s.gestures||[])rows.push({...e,hit:e})
  for(const hit of s.evidence||[])if(hit.kind==='transferReview'){
   rows.push({...hit,hit,id:hit.id||'transfer'+hit.trackId+'-'+hit.t,title:hit.label+' · check holder change'})
  }
  for(const [key,n] of decisions)if(n.confirmed)rows.push({...n,id:key,title:names[n.kind]||n.label,marked:true})
  if(!currentURL&&!machineOnly)for(const e of sample){
   const hit=e.reviewedSample?e:e.kind==='wrists'?arms.find(a=>a.t===e.t):s.candidates.find(a=>a.kind===e.kind&&Math.abs((a.t??a.start)-e.t)<.4)
   const key=hit&&reviewKey(hit)
   if(!e.marked&&key&&decisions.has(key))continue
   if(!e.marked&&!hit)continue
   if(!rows.some(r=>r.kind===e.kind&&Math.abs(r.t-e.t)<.25&&Math.hypot(r.x-e.x,r.y-e.y)<.1))rows.push({...e,hit})
  }
  for(const item of s.timeline){
   if(item.kind==='separation'&&rows.some(r=>['contact','handshake'].includes(r.kind)&&Math.abs(r.t-item.t)<.6))continue
   if(rows.some(r=>r.kind===item.kind&&Math.abs(r.t-item.t)<.5))continue
   const hit=(['wrists','reach'].includes(item.kind)?arms:s.candidates).find(a=>a.kind===item.kind&&(a.t??a.start)===item.t)
   if(hit)rows.push({...hit,hit,t:item.t,id:reviewKey(hit),title:names[item.kind]})
  }
  for(const e of s.signals||[]){
   if(!['object','route','arc'].includes(e.kind))continue
   if(e.kind==='route'&&rows.some(r=>r.kind==='return'&&Math.abs(r.t-e.t)<1.5))continue
   rows.push(e)
  }
  if(currentURL||machineOnly){
   for(const d of s.details.slice(0,24))rows.push({id:'shape'+d.start+d.originX,kind:'object',title:d.shape+' white shape',t:d.start,x:d.originX,y:d.originY,scale:.09})
   if(currentURL)for(const ev of events.filter(e=>!e.cut&&e.label!=='person').slice(0,24)){
    const row=objectAt(ev)
    if(row)rows.push({...row,routine:!ev.alert})
   }
  }
  return rows.sort((a,b)=>a.t-b.t)
 }
 function objectAt(ev){
  const frame=[...samples.values()].find(f=>Math.abs(f.t-ev.start)<.05)
  const b=frame?.boxes.find(b=>b.label===ev.label&&(!ev.alert||!zone||((b.x+b.x2)/2>=zone.x&&(b.x+b.x2)/2<=zone.x2&&b.y2>=zone.y&&b.y2<=zone.y2)))
  if(b)return {kind:'object',title:ev.label,id:ev.label+ev.start,t:ev.start,x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,box:b,scale:b.y2-b.y}
 }
 function render(s){
  moments=gather(s)
  const shown=moments.filter(e=>tab==='All'?!e.routine:(tab==='Marked'?e.marked:tab==='Objects'?e.kind==='object':e.kind!=='object'))
  const key=JSON.stringify([tab,selected?.id,scanning,v.duration,shown.map(e=>[e.id,e.t,e.title,e.x,e.y])])
  if(key===signature)return
  signature=key
  buildCues()
  const list=$('moments'),scroll=list.scrollTop
  currentRow=null;shownRows=[]
  list.replaceChildren();$('pins').replaceChildren()
  say('momentCount',shown.length)
  for(const e of shown){
   const b=document.createElement('button')
   b.style.setProperty('--c',color(e))
   b.setAttribute('aria-pressed',e.id===selected?.id)
   b.disabled=scanning
   const preview=e.thumb?'moments/'+e.thumb+'.jpg':cover(e)
   const pic=document.createElement(preview?'img':'span')
   pic.className='preview'
   if(preview){pic.src=preview;pic.alt=''}
   else pic.textContent=e.kind==='object'?'◇':e.marked?'✓':'↗'
   const body=document.createElement('span'),name=document.createElement('b'),state=document.createElement('small'),at=document.createElement('time')
   name.textContent=e.title;state.textContent=label(e);at.textContent=stamp(e.t)
   body.append(name,state);b.append(pic,body,at);b.onclick=()=>select(e)
   list.append(b);shownRows.push({t:e.t,b})
   if(v.duration&&e.t<=v.duration){
    const pin=document.createElement('button')
    pin.style.left=100*e.t/v.duration+'%';pin.style.setProperty('--c',color(e))
    pin.title=e.title+' · '+stamp(e.t);pin.setAttribute('aria-label',pin.title);pin.onclick=b.onclick;pin.disabled=scanning
    $('pins').append(pin)
   }
  }
  list.scrollTop=scroll;rowAt(v.currentTime)
  if(!shown.length)list.textContent=currentURL&&!s.frames?'Play or scan your video to find moments.':'No matching moments yet.'
 }
 function zoom(on){
  zoomed=on
  $('zoomBtn').setAttribute('aria-pressed',on);say('zoomBtn',on?'Zoom out':'Zoom in')
  for(const el of [v,layer]){
   el.style.transformOrigin=((selected?.x??.5)*100)+'% '+((selected?.y??.5)*100)+'%'
   el.style.transform=on?'scale(2)':''
  }
 }
 $('similar').onclick=()=>{
  const panel=$('related')
  if(!selected||scanning)return
  panel.hidden=!panel.hidden
  $('similar').setAttribute('aria-expanded',String(!panel.hidden))
  if(panel.hidden)return
  const raw=evidenceReport()
  const frames=raw?.tracks?.length&&selected.kind!=='object'?MotionTCN.regularize(importTracks(raw,raw.duration)):motionCache?.signalTracks
  const matches=relatedPaths(frames,selected)
  panel.replaceChildren()
  const note=document.createElement('small')
  note.textContent=matches.length?'Similar movement in this video · check each match':'No close match with three seconds of continuous tracking. Gaps can hide events.'
  panel.append(note)
  for(const hit of matches){
   const button=document.createElement('button')
   button.textContent='▶  '+stamp(hit.t)+'  '+hit.title
   button.onclick=()=>select(hit)
   panel.append(button)
  }
 }
 function highlight(e){
  $('related').hidden=true
  $('similar').setAttribute('aria-expanded','false')
  $('similar').hidden=!e||e.kind==='similar'||!Number.isFinite(e.x)
  clearedAt=e?null:v.currentTime
  selected=e;active='';$('contextReplay').hidden=!e
  $('selected').hidden=!e
  if(e){
   say('selection',e.title+' · '+stamp(e.t));say('source',label(e))
   $('selection').style.color=color(e)
   $('closeup').hidden=!Number.isFinite(e.x)
   $('unmark').hidden=!decisions.has(e.id)
  }
  zoom(zoomed&&!!e);paint()
 }
 function select(e){
  if(scanning)return
  cancel();draw(false);stopInspect();stopReel();v.pause()
  $('inspect').hidden=true
  highlight(e)
  v.currentTime=e.t
  clock()
  dirty=true;report()
  if($('stage').getBoundingClientRect().top<0||$('stage').getBoundingClientRect().bottom>window.innerHeight)$('stage').scrollIntoView({block:'center',behavior:'smooth'})
 }
 function current(){
  if(!v.paused||scanning||clearedAt!==null&&Math.abs(clearedAt-v.currentTime)<.24)return
  if(selected&&Math.abs(v.currentTime-selected.t)<.045)return selected

 }
 function buildCues(){
  const list=$('cueList')
  list.replaceChildren()
  cues=[];activeCue=null
  for(const e of moments){
   if(e.kind==='armsOpen'&&!e.salient)continue
   if(!e.context&&!['armsOpen','handshake','contact','return','reach','wrists','transferReview','approach','separation'].includes(e.kind))continue
   const strong=e.context||e.kind==='armsOpen'||e.kind==='handshake'||e.kind==='return'||e.kind==='contact'||e.kind==='transferReview'
   const button=document.createElement('button')
   button.textContent=stamp(e.t)+'  '+e.title
   button.disabled=scanning
   button.style.setProperty('--tone',color(e))
   button.onclick=()=>select(e)
   const cue={e,button,strong,start:e.t-(e.kind==='return'?.35:.48),end:e.t+(e.kind==='return'?1.25:.65)}
   if(e.kind==='armsOpen'){cue.start=e.start-.1;cue.end=e.end+.2}
   cues.push(cue)
   if(strong)list.append(button)
  }
  if(!list.children.length)for(const c of cues)list.append(c.button)
  if(!cues.length)list.textContent='Interaction markers appear as you scan.'
  cues.sort((a,b)=>Number(b.strong)-Number(a.strong))
 }
 function drawCue(){
  const t=playbackTime
  const c=cues.find(c=>t>=c.start&&t<=c.end)
  if(!c)return false
  const {e}=c,source=tracks()
  if(e.kind==='temporal'){
   const flag=document.createElement('span')
   flag.className='cueCaption'
   flag.style.setProperty('--tone',color(e))
   flag.style.left='50%';flag.style.top='8px'
   flag.textContent=e.title+' · review'
   layer.append(flag)
   return true
  }
  if(c.source!==source){
   c.source=source
   if(e.context&&e.kind==='object')c.ids=[]
   else if((source===dense||source===gpuTracks)&&(e.kind==='armsOpen'||e.context))c.ids=[e.trackId]
   else if((source===gpuTracks||source===dense)&&e.pair)c.ids=e.pair
   else c.ids=source.nearby(e)
  }
  const frame=source.at(t)
  const boxes=e.context&&e.kind==='object'?(motionCache?.signalTracks?playbackTracks([], .5, motionCache.signalTracks).at(t).filter(b=>b.label===e.label&&b.trackId===e.trackId):[]):c.ids.map(id=>frame.find(b=>b.trackId===id)).filter(Boolean)
  if(!boxes.length)return true
  const mid=boxes.reduce((sum,b)=>sum+(b.x+b.x2)/2,0)/boxes.length
  const top=Math.min(...boxes.map(b=>b.y))
  const caption=document.createElement('span')
  caption.className='cueCaption'
  caption.textContent=e.kind==='return'?'P'+String(boxes[0].trackId).padStart(2,'0')+'  ·  Double-back':e.title
  caption.style.setProperty('--tone',color(e))
  caption.style.left=100*Math.max(.2,Math.min(.8,mid))+'%'
  caption.style.top='max(3px, calc('+top*100+'% - 48px))'
  layer.append(caption)
  for(const b of boxes){
   const arrow=document.createElement('span')
   arrow.className='cuePointer'
   arrow.style.setProperty('--tone',color(e))
   arrow.style.left=50*(b.x+b.x2)+'%'
   arrow.style.top=100*b.y+'%'
   if(b.weak){arrow.style.opacity='.62';arrow.title='Low-confidence detection'}
   layer.append(arrow)
  }
  return true
 }

 function overlay(){
  if(v.seeking)return
  if(!v.paused&&!scanning&&cuesOn&&drawCue())return

  const e=current()
  if(!e||!Number.isFinite(e.x)||!layer.clientWidth)return
  const h=Math.min(.9,Math.max(.06,e.scale||.19)),w=Math.min(.95,h*layer.clientHeight/layer.clientWidth)
  const x=Math.min(1-w,Math.max(0,e.x-w/2)),y=Math.min(1-h,Math.max(0,e.y-h/2))
  const box=rect(e.box||{x,y,x2:x+w,y2:y+h},'spot')
  box.style.setProperty('--c',color(e))
  const text=document.createElement('span')
  text.textContent=e.title
  if(y*layer.clientHeight<34)text.style.top='100%'
  if(e.x<.22){text.style.left='0';text.style.transform='none'}
  if(e.x>.78){text.style.right='0';text.style.left='auto';text.style.transform='none'}
  box.append(text)
 }
 function clock(t=v.currentTime){
  playbackTime=t
  if(!scanning)rowAt(t)
  if(selected&&!inspectionActive&&!v.paused&&(t-selected.t>1.3||t-selected.t< -1.6)){
   highlight(null);dirty=true
  }
  const next=!scanning&&cues.find(c=>t>=c.start&&t<=c.end)
  const changed=next!==activeCue
  if(changed){
   activeCue?.button.classList.toggle('playing',false)
   activeCue=next
   activeCue?.button.classList.toggle('playing',true)
   if(next?.button.parentElement){
    const list=$('cueList'),item=next.button
    if(item.offsetLeft<list.scrollLeft||item.offsetLeft+item.offsetWidth>list.scrollLeft+list.clientWidth)
     list.scrollLeft=Math.max(0,item.offsetLeft-8)
   }
  }
  if(!v.paused&&(visible||selected||next||changed)&&!scanning)paint()

  $('seek').style.setProperty('--played',100*v.currentTime/(v.duration||1)+'%')
  const id=current()?.id||''
  if(active!==id){active=id;paint()}
 }
 function cancel(){
  marking=false;layer.classList.toggle('marking',false);$('markPanel').hidden=true
 }
 function place(ev){
  if(!marking)return false
  ev.preventDefault()
  const {x,y}=point(ev),t=v.currentTime,kind=$('markType').value==='Handshake'?'handshake':'object'
  const title=kind==='object'?$('objectName').value.trim()||'Object':'Handshake'
  const id='point-'+(++serial)
  const note={label:title,t,x,y,kind,scale:kind==='object'?.09:.18,source:'manual',confirmed:true,detail:'Reviewer marked '+title+' at '+stamp(t)+'.'}
  decisions.set(id,note);$('objectName').value=''
  select({...note,id,title,marked:true})
  return true
 }
 function inspect(e){
  highlight({...e,id:e.key,t:e.t??(e.start+e.end)/2,title:e.title||names[e.kind]||e.shape||'Close encounter',kind:e.object?'object':e.kind})
 }
 function reviewed(id){
  $('inspect').hidden=true
  const n=decisions.get(id)
  if(n?.confirmed){highlight({...n,id,title:names[n.kind]||n.label,marked:true});v.currentTime=n.t}
  else highlight(null)
 }
 function filter(next){
  tab=next
  for(const b of $('tabs').children)b.setAttribute('aria-pressed',b.dataset.tab===tab)
  $('moments').scrollTop=0;dirty=true;report()
 }
 for(const b of $('tabs').children)b.onclick=()=>filter(b.dataset.tab)
 $('mark').onclick=()=>{
  if(scanning||!v.readyState)return
  stopInspect();stopReel();draw(false);v.pause();zoom(false);highlight(null)
  $('inspect').hidden=true;marking=true;layer.classList.toggle('marking',true);$('markPanel').hidden=false
 }
 $('markType').onchange=()=>{$('objectName').hidden=$('markType').value==='Handshake'}
 $('cancelMark').onclick=cancel
 $('unmark').onclick=()=>{if(selected)decisions.delete(selected.id);$('clearFocus').click()}
 $('clearFocus').onclick=()=>{stopInspect();$('inspect').hidden=true;highlight(null);dirty=true;report()}
 $('contextReplay').onclick=()=>{
  if(!selected||scanning)return
  stopInspect();stopReel();draw(false)
  const t=selected.t
  v.currentTime=Math.max(0,t-1.15)
  v.play().catch(()=>status('Tap Play to continue.'))
 }
 $('closeup').onclick=()=>{
  if(!selected||scanning)return
  const e=selected
  focus={...e,start:e.t-.25,end:e.t+.4,...e.hit,key:e.hit?reviewKey(e.hit):e.id,object:['raw','object'].includes(e.kind)||!!e.marked}
  inspectPair()
  highlight(e)
 }
 $('zoomBtn').onclick=()=>zoom(!zoomed)
 $('expand').onclick=()=>{
  const on=document.body.classList.toggle('wide')
  $('expand').setAttribute('aria-pressed',on);$('expand').querySelector('span').textContent=on?'Collapse':'Expand'
  $('viewer').scrollIntoView({block:'nearest'})
 }
 document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){
   if(marking)cancel()
   else if(document.body.classList.contains('wide'))$('expand').click()
   else $('clearFocus').click()
  }
 })
 v.onclick=()=>{if(!marking&&!drawing)$('play').click()}
 v.addEventListener('play',cancel)
 $('more').onclick=()=>{
  const folded=$('brief').classList.toggle('folded')
  say('more',folded?'Read more':'Show less');$('more').setAttribute('aria-expanded',!folded)
 }
 $('brief').classList.add('folded')
 function reset(){previews.clear();shownRows=[];currentRow=null;moments=[];cancel();highlight(null);signature='';tab='All';for(const b of $('tabs').children)b.setAttribute('aria-pressed',b.dataset.tab==='All')}
 function loaded(){
  playbackTime=0;previousCache=linked=null
  $('film').classList.toggle('demo',!currentURL)
  $('strip').width=1536
  if(currentURL)$('analysis').open=true
 }
 function thumbnail(t){
  if(!currentURL||!Number.isFinite(v.duration)||!v.videoWidth||!detailCanvas.width)return
  const key=Math.round(t*2)
  if(previews.has(key))return
  const target=$('strip'),i=Math.min(15,Math.floor(t/v.duration*16))
  const source=detailCanvas
  const c=document.createElement('canvas');c.width=144;c.height=96
  const scale=Math.max(144/source.width,96/source.height)
  c.getContext('2d').drawImage(source,(144-source.width*scale)/2,(96-source.height*scale)/2,source.width*scale,source.height*scale)
  target.getContext('2d').drawImage(c,i*96,0,96,72)
  if(previews.size>=300)previews.delete(previews.keys().next().value)
  if(c.toDataURL)previews.set(key,{t,src:c.toDataURL('image/jpeg',.72)})
 }
 function step(amount){
  if(scanning||!Number.isFinite(v.duration))return
  v.pause();highlight(null);v.currentTime=Math.max(0,Math.min(v.duration,v.currentTime+amount))
 }
 $('back').onclick=()=>step(-1)
 $('forward').onclick=()=>step(1)
 $('quickScan').onclick=()=>{if(!ready){$('toolbox').open=$('analysis').open=true;return}$('full').click()}
 document.addEventListener('keydown',e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.target.closest('input,button,select,textarea,summary,[contenteditable]'))return
  if(e.code==='Space'){e.preventDefault();$('play').click()}
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}
 })
 v.addEventListener('play',()=>{playbackTime=v.currentTime;paint()})
 v.addEventListener('pause',()=>paint())
 v.addEventListener('seeked',()=>{playbackTime=v.currentTime;paint()})
 new ResizeObserver(()=>{layout();paint()}).observe(v)
 function closest(t,kind){
  return moments.filter(e=>(!kind||e.kind===kind)&&Math.abs(e.t-t)<.25&&Number.isFinite(e.x)).sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t))[0]
 }
 function query(t,kind){
  const match=closest(t,kind)
  if(match)select(match)
  else jumpTo(t)
 }
 return {audit:select,tracked,thumbnail,chapter:(t,kind)=>highlight(closest(t,kind)),queryObject:e=>{filter("Objects");select(e)},query,render,paint:overlay,clock,place,cancel,inspect,reviewed,reset,loaded,event:e=>highlight(objectAt(e))}
})()
studio.loaded()
dirty=true;report()
if(location.hash==='#second-handshake'){
 const reveal=()=>studio.query(17.2,'handshake')
 if(v.readyState>=1)reveal()
 else v.addEventListener('loadedmetadata',reveal,{once:true})
}
