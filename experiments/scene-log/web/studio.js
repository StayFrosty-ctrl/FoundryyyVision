// Presentation only. Sample annotations never enter model inputs.
studio=(()=>{
 const names={return:'Double-back',approach:'Approach to pair',separation:'Close pass',wrists:'Wrist proximity',reach:'Mutual reach',handshake:'Handshake',sizePeak:'Size change',proximity:'Close encounter'}
 const sample=[
  ['handshake',4.1,.52,.38,.18,'Handshake','handshake',true],
  ['roll',3.25,.541,.412,.078,'Narrow white item','object',true],
  ['sheet',4.1,.737,.504,.083,'White sheet','object',true],
  ['approach',6.25,.514,.38,.23,'Approach to pair','approach'],
  ['turn',7.75,.356,.36,.19,'Double-back','return'],
  ['wrists',7.9,.526,.36,.16,'Possible greeting','wrists'],
  ['second',14.75,.55,.39,.24,'Approach to pair','approach'],
  ['pass',17.25,.59,.42,.21,'Close pass','separation']
 ].map(([thumb,t,x,y,scale,title,kind,marked])=>({thumb,t,x,y,scale,title,kind,marked,id:thumb}))
 const color=e=>e.kind==='object'?'var(--gold)':e.marked?'var(--mint)':'var(--accent)'
 const label=e=>e.marked?(e.thumb?'Reviewed sample':'Marked'):e.kind==='object'?'Possible object':'For review'
 let clearedAt=null,selected=null,tab='All',zoomed=false,marking=false,moments=[],signature='',active='',serial=0
 const stamp=t=>time(t)+'.'+Math.floor((t+.00001)*10)%10
 function gather(s){
  const rows=[...promptRows]
  for(const hit of s.evidence||[])if(hit.kind==='transferReview'){
   rows.push({...hit,id:'transfer'+hit.trackId+'-'+hit.t,title:hit.label+' · check holder change'})
  }
  for(const [key,n] of decisions)if(n.confirmed)rows.push({...n,id:key,title:names[n.kind]||n.label,marked:true})
  if(!currentURL)for(const e of sample){
   const hit=e.kind==='wrists'?arms.find(a=>a.t===e.t):s.candidates.find(a=>a.kind===e.kind&&Math.abs((a.t??a.start)-e.t)<.4)
   const key=hit&&reviewKey(hit)
   if(!e.marked&&key&&decisions.has(key))continue
   if(!e.marked&&!hit)continue
   if(!rows.some(r=>r.kind===e.kind&&Math.abs(r.t-e.t)<.25&&Math.hypot(r.x-e.x,r.y-e.y)<.1))rows.push({...e,hit})
  }
  for(const item of s.timeline){
   if(rows.some(r=>r.kind===item.kind&&Math.abs(r.t-item.t)<.5))continue
   const hit=(['wrists','reach'].includes(item.kind)?arms:s.candidates).find(a=>a.kind===item.kind&&(a.t??a.start)===item.t)
   if(hit)rows.push({...hit,hit,t:item.t,id:reviewKey(hit),title:names[item.kind]})
  }
  if(currentURL){
   for(const d of s.details.slice(0,24))rows.push({id:'shape'+d.start+d.originX,kind:'object',title:d.shape+' white shape',t:d.start,x:d.originX,y:d.originY,scale:.09})
   for(const ev of events.filter(e=>!e.cut&&e.label!=='person').slice(0,24)){
    const row=objectAt(ev)
    if(row)rows.push(row)
   }
  }
  return rows
 }
 function objectAt(ev){
  const frame=[...samples.values()].find(f=>Math.abs(f.t-ev.start)<.05)
  const b=frame?.boxes.find(b=>b.label===ev.label&&(!ev.alert||!zone||((b.x+b.x2)/2>=zone.x&&(b.x+b.x2)/2<=zone.x2&&b.y2>=zone.y&&b.y2<=zone.y2)))
  if(b)return {kind:'object',title:ev.label,id:ev.label+ev.start,t:ev.start,x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,box:b,scale:b.y2-b.y}
 }
 function render(s){
  moments=gather(s)
  const shown=moments.filter(e=>tab==='All'||(tab==='Marked'?e.marked:tab==='Objects'?e.kind==='object':e.kind!=='object'))
  const key=JSON.stringify([tab,selected?.id,scanning,v.duration,shown.map(e=>[e.id,e.t,e.title,e.x,e.y])])
  if(key===signature)return
  signature=key
  const list=$('moments'),scroll=list.scrollTop
  list.replaceChildren();$('pins').replaceChildren()
  say('momentCount',shown.length)
  for(const e of shown){
   const b=document.createElement('button')
   b.style.setProperty('--c',color(e))
   b.setAttribute('aria-pressed',e.id===selected?.id)
   b.disabled=scanning
   const pic=document.createElement(e.thumb?'img':'span')
   pic.className='preview'
   if(e.thumb){pic.src='moments/'+e.thumb+'.jpg';pic.alt=''}
   else pic.textContent=e.kind==='object'?'◇':e.marked?'✓':'↗'
   const body=document.createElement('span'),name=document.createElement('b'),state=document.createElement('small'),at=document.createElement('time')
   name.textContent=e.title;state.textContent=label(e);at.textContent=stamp(e.t)
   body.append(name,state);b.append(pic,body,at);b.onclick=()=>select(e)
   list.append(b)
   if(v.duration&&e.t<=v.duration){
    const pin=document.createElement('button')
    pin.style.left=100*e.t/v.duration+'%';pin.style.setProperty('--c',color(e))
    pin.title=e.title+' · '+stamp(e.t);pin.setAttribute('aria-label',pin.title);pin.onclick=b.onclick;pin.disabled=scanning
    $('pins').append(pin)
   }
  }
  list.scrollTop=scroll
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
 function highlight(e){
  clearedAt=e?null:v.currentTime
  selected=e;active=''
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
  if(scanning||clearedAt!==null&&Math.abs(clearedAt-v.currentTime)<.24)return
  if(selected&&Math.abs(v.currentTime-selected.t)<(selected.kind==='object'?.27:.55))return selected
  return moments.find(e=>e.marked&&Math.abs(v.currentTime-e.t)<.22)
 }
 function overlay(){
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
 function clock(){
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
 $('closeup').onclick=()=>{
  if(!selected||scanning)return
  const e=selected
  focus={...e,start:e.t-.25,end:e.t+.4,...e.hit,key:e.hit?reviewKey(e.hit):e.id,object:e.kind==='object'||!!e.marked}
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
 function reset(){moments=[];cancel();highlight(null);signature='';tab='All';for(const b of $('tabs').children)b.setAttribute('aria-pressed',b.dataset.tab==='All')}
 function loaded(){
  if(currentURL){$('analysis').open=true;return}
  if(v.readyState>=1)select(sample[0])
  else v.addEventListener('loadedmetadata',()=>{if(!currentURL)select(sample[0])},{once:true})
 }
 new ResizeObserver(()=>{layout();paint()}).observe(v)
 function query(t){
  const match=moments.find(e=>Math.abs(e.t-t)<.25&&Number.isFinite(e.x))
  if(match)select(match)
  else jumpTo(t)
 }
 return {queryObject:e=>{filter("Objects");select(e)},query,render,paint:overlay,clock,place,cancel,inspect,reviewed,reset,loaded,event:e=>highlight(objectAt(e))}
})()
studio.loaded()
dirty=true;report()
