// Independent decoder for evidence stills. Never move the main playhead to render them.
const reviewDesk=(()=>{
 let queue=[],index=0,decoder=null,revision=0,key='',data=null
 const judgments=new Map()
 function close(){
  revision++
  if(decoder){decoder.pause();decoder.removeAttribute('src');decoder.load();decoder=null}
 }
 function clear(){
  close()
  judgments.clear()
  queue=[];index=0;key='';data=null
  $('reviewDesk').hidden=true
  $('reviewTiles').replaceChildren()
 }
 function examples(){
  return [...judgments].map(([id,outcome])=>{
   const r=queue.find(e=>e.id===id)
   return {schema:'review-example-v1',video_sha256:key,outcome,proposal:r,
    useForTest:outcome!=='uncertain',source:'reviewer'}
  })
 }
 function refresh(){
  const r=queue[index]
  $('reviewChoice').value=judgments.get(r.id)||''
  say('reviewTotal',(index+1)+' / '+queue.length)
  say('reviewStatus',judgments.size+' reviewed · Export session JSON to keep corrections.')
 }
 function display(){
  close()
  const r=queue[index],ticket=revision
  $('reviewTiles').replaceChildren()
  if(!r)return
  refresh()
  say('reviewHeading',r.t.toFixed(2)+'s · '+r.title)
  say('reviewReason',r.reason+(r.pair.length?' Track '+r.pair.join(' + ')+'.':''))
  const tasks=[]
  for(const [offset,name] of [[-1,'Before'],[0,'Moment'],[1,'After']]){
   const t=r.t+offset,button=document.createElement('button')
   const canvas=document.createElement('canvas'),caption=document.createElement('span')
   canvas.width=360;canvas.height=240
   button.disabled=t<0||t>=data.duration
   caption.textContent=button.disabled?name+' unavailable':name+' · '+t.toFixed(1)+'s'
   button.append(canvas,caption)
   $('reviewTiles').append(button)
   button.onclick=()=>{if(!scanning){v.pause();v.currentTime=t}}
   if(!button.disabled)tasks.push({t,canvas})
  }
  if(!v.currentSrc)return
  const media=decoder=document.createElement('video')
  media.muted=true;media.playsInline=true;media.preload='auto'
  function next(){
   if(ticket!==revision)return
   if(!tasks.length){close();return}
   const {t,canvas}=tasks.shift()
   const draw=()=>{
    if(revision!==ticket)return
    media.onseeked=null
    const H=media.videoHeight,W=media.videoWidth
    const h=Math.min(H,W/1.5,Math.max(24,H*r.scale*1.55)),w=h*1.5
    const x=Math.min(W-w,Math.max(0,r.x*W-w/2)),y=Math.min(H-h,Math.max(0,r.y*H-h/2))
    canvas.getContext('2d').drawImage(media,x,y,w,h,0,0,360,240)
    next()
   }
   if(Math.abs(media.currentTime-t)<.001)draw()
   else{media.onseeked=draw;media.currentTime=t}
  }
  media.onloadeddata=()=>{media.onloadeddata=null;next()}
  media.onerror=()=>{if(ticket===revision)say('reviewStatus','Could not load stills. Use Jump to moment.')}
  media.src=v.currentSrc
 }
 function load(report){
  if(key!==report.video_sha256)clear()
  data=report;key=report.video_sha256
  queue=reviewPlan(report,sceneSignals(report,signalTracks(report,[])))
  for(const id of judgments.keys())if(!queue.some(r=>r.id===id))judgments.delete(id)
  index=0
  $('reviewDesk').hidden=!queue.length
  display()
 }
 $('reviewExport').onclick=()=>$('save').click()
 $('reviewPrev').onclick=()=>{if(queue.length){index=(index+queue.length-1)%queue.length;display()}}
 $('reviewNext').onclick=()=>{if(queue.length){index=(index+1)%queue.length;display()}}
 $('reviewPlay').onclick=()=>{
  const r=queue[index]
  if(r)studio.audit({...r,kind:'raw',detail:r.reason})
 }
 $('reviewChoice').onchange=()=>{
  const r=queue[index],value=$('reviewChoice').value
  if(!r)return
  if(value)judgments.set(r.id,value)
  else judgments.delete(r.id)
  refresh()
 }
 return {load,clear,examples}
})()
