const $=id=>document.getElementById(id),v=$('v'),layer=$('layer')
const say=(id,value)=>$(id).textContent=value
const time=t=>[Math.floor(t/60),Math.floor(t%60)].map(x=>String(x).padStart(2,'0')).join(':')
const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d',{willReadFrequently:true})
canvas.width=canvas.height=416
let worker,ready=false,busy=false,epoch=0,last=-1,previous,boxes=[],zone=null,drawing=false,anchor=null
let currentURL,visible=true,samples=new Map(),events=[],ticks=[],paints=[],pending=null,dirty=true
function status(msg){say('load',msg)}
function fail(){
 if(scanning)finish(false)

 ready=false;busy=false;status('Detection unavailable. Reload the page to retry. You can still play the video.')
}
function layout(){
 if(!v.videoWidth)return
 const scale=Math.min(v.clientWidth/v.videoWidth,v.clientHeight/v.videoHeight)
 const width=v.videoWidth*scale,height=v.videoHeight*scale
 Object.assign(layer.style,{width:width+'px',height:height+'px',left:(v.clientWidth-width)/2+'px',top:(v.clientHeight-height)/2+'px'})
}
function rect(b,cls){
 const el=document.createElement('div');el.className=cls
 el.style.cssText='left:'+100*b.x+'%;top:'+100*b.y+'%;width:'+100*(b.x2-b.x)+'%;height:'+100*(b.y2-b.y)+'%'
 layer.append(el);return el
}
function paint(){
 layer.replaceChildren()
 if(zone)rect(zone,'zone')
 if(!visible)return
 for(const b of boxes){
  if($('layerSelect').value==='person'&&b.label!=='person')continue
  if($('layerSelect').value==='vehicle'&&!['truck','motorcycle','car','bus'].includes(b.label))continue
  const el=rect(b,'box'),label=document.createElement('span')
  el.style.setProperty('--c',b.label==='person'?'#c1f871':'#79ddff')
  label.textContent=b.label+' '+Math.round(b.score*100)+'%'
  if(b.x>.7)label.style.cssText='right:0;left:auto'
  if(b.y*layer.clientHeight<18)label.style.top='0'
  el.append(label)
 }
}
function scan(force=false){
 if(scanning&&!force)return
 if(!ready||busy||v.seeking||v.readyState<2||drawing||Math.abs(v.currentTime-last)<.12)return
 const scale=416/Math.max(v.videoWidth,v.videoHeight),w=Math.round(v.videoWidth*scale),h=Math.round(v.videoHeight*scale)
 ctx.fillStyle='black';ctx.fillRect(0,0,416,416)
 ctx.drawImage(v,(416-w)/2,(416-h)/2,w,h)
 const pixels=ctx.getImageData(0,0,416,416).data
 const gray=[]
 for(let y=8;y<416;y+=16)for(let x=8;x<416;x+=16){
  if(Math.abs(x-208)<w/2&&Math.abs(y-208)<h/2)gray.push(pixels[(416*y+x)*4+1])
 }
 const t=scanning?Math.min(position*.5+.25,v.duration-.001):v.currentTime
 let cut=false
 if(previous&&previous.t<t&&t-previous.t<1.5){
  const delta=gray.map((n,i)=>n-previous.gray[i])
  const mean=delta.reduce((a,b)=>a+b,0)/delta.length
  cut=delta.filter(n=>Math.abs(n-mean)>35).length>delta.length*.48
 }
 previous={gray,t};pending={t,cut};last=t;busy=true
 worker.postMessage({id:epoch,t,pixels,w,h},[pixels.buffer])
}
function readyFrame({data}){
 busy=false
 if(data.error)return fail()
 if(data.ready){ready=true;$('full').disabled=false;status('Detector ready · Tap Play or choose a video. Processing stays on this device.');scan();return}
 if(data.id!==epoch)return
 ticks.push(performance.now())
 const item={...pending,boxes:data.boxes}
 samples.set(Math.floor(item.t*10),item)
 dirty=true
 if(scanning){
  position++
  $('meter').value=position
  say('progress',position+' / '+total+' frames')
  if(position>=total)finish(true)
  else advance()
  return
 }
 if(Math.abs(v.currentTime-data.t)<.8){
  boxes=data.boxes;paint()
  say('tags',[...new Set(boxes.map(b=>b.label))].map(k=>k+' × '+boxes.filter(b=>b.label===k).length).join('   ·   ')||'No supported objects detected')
 }
}
function report(){
 if(!dirty)return
 dirty=false
 const limit=Math.min(600,Math.max(0,Number($('threshold').value)||0))
 events=summarize(samples,zone,limit,$('kind').value)
 activityRibbon($('ribbon'),samples,v.duration,events)
 const summary=sceneSummary(samples,events,v.duration)
 say('brief',summary.summary)
 say('stats',samples.size+' sampled frames · '+Math.floor(summary.coverage)+'% of half-second intervals sampled')
 const markers=$('markers')
 markers.replaceChildren()
 function marker(label,t){
  const b=document.createElement('button')
  b.textContent=label+' · '+time(t)
  b.disabled=scanning
  b.onclick=()=>{v.pause();v.currentTime=t;$('stage').scrollIntoView({block:'center'})}
  markers.append(b)
 }
 if(summary.peak)marker('Peak',summary.peakAt)
 if(summary.pauses.length)marker('Possible pause',summary.pauses[0].start)
 if(summary.flags.length)marker('Zone flag',summary.flags[0].start)
 updateChapters(summary)
 const mode=$('filter').value
 const list=$('timeline');list.replaceChildren()
 const shown=events.filter(e=>mode==='all'||(mode==='alerts'?e.alert:e.cut)).reverse()
 for(const e of shown.slice(0,100)){
  const button=document.createElement('button')
  button.textContent=(e.alert?'Zone · ':'')+e.label
  if(e.alert)button.className='warn'
  const line=document.createElement('span');line.className='mono dim'
  line.textContent=time(e.start)+' – '+time(e.end)+'   /   '+e.n+' samples'
  button.append(line);button.onclick=()=>{if(scanning)return;stopReel();v.pause();v.currentTime=e.start;$('stage').scrollIntoView({block:'center',behavior:'smooth'})}
  list.append(button)
 }
 if(!shown.length)list.textContent='No matching intervals'
 if(shown.length>100)list.append('Latest 100 shown. Export for all events.')
}
function invalidate(){
 epoch++;last=-1;previous=null;boxes=[];ticks=[];paints=[];paint();say('tags','')
}
function reset(){
 stopReel()
 asked="";say("answer","");samples.clear();invalidate();dirty=true;report()
}
function load(src,name){
 $('question').value='';say('progress','Two samples per second')
 stopReel();v.pause();if(currentURL)URL.revokeObjectURL(currentURL)
 currentURL=src.startsWith('blob:')?src:null
 zone=null;draw(false);reset();say('name',name);v.src=src;v.load()
 say('provenance',currentURL?'On-device analysis · Session only':'Precomputed sample · NanoDet at 2 Hz')
 if(!currentURL)seedDemo()
}
$('layerSelect').onchange=paint
$('ribbon').onclick=e=>{
 if(scanning||!Number.isFinite(v.duration))return
 const r=e.currentTarget.getBoundingClientRect()
 v.pause();v.currentTime=v.duration*Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))
}
function draw(on){
 drawing=on;anchor=null;layer.classList.toggle('draw',on);say('draw',on?'Cancel drawing':'Draw zone')
 say('hint',on?'Drag across the video to mark a rectangle.':zone?'Rule applied to all sampled frames in this clip.':'Draw a rectangle on a steady view. Flag repeated detections inside it.')
}
function point(e){
 const r=layer.getBoundingClientRect(),clamp=n=>Math.max(0,Math.min(1,n))
 return {x:clamp((e.clientX-r.left)/r.width),y:clamp((e.clientY-r.top)/r.height)}
}
layer.onpointerdown=e=>{if(drawing){anchor=point(e);layer.setPointerCapture(e.pointerId)}}
layer.onpointermove=e=>{
 if(!anchor)return
 const p=point(e)
 zone={x:Math.min(anchor.x,p.x),y:Math.min(anchor.y,p.y),x2:Math.max(anchor.x,p.x),y2:Math.max(anchor.y,p.y)}
 paint()
}
layer.onpointerup=e=>{
 if(!anchor)return
 layer.onpointermove(e)
 if(zone.x2-zone.x<.02||zone.y2-zone.y<.02)zone=null
 draw(false);paint();dirty=true;report()
}
layer.onpointercancel=()=>{zone=null;draw(false);paint();dirty=true}
$('draw').onclick=()=>{v.pause();draw(!drawing)}
$('clear').onclick=()=>{zone=null;draw(false);paint();dirty=true}
$('show').onclick=()=>{visible=!visible;$('show').classList.toggle('active',visible);say('show',visible?'Boxes on':'Boxes off');paint()}
$('choose').onclick=()=>$('file').click()
$('file').onchange=e=>{const f=e.target.files[0];if(f)load(URL.createObjectURL(f),f.name);e.target.value=''}
$('sample').onclick=()=>load('sample.mp4','Campus crossing · 20s')
$('play').onclick=()=>{draw(false);if(v.paused)v.play().catch(()=>status('Could not play this file. Try H.264 MP4.'));else v.pause()}
$('speed').onchange=()=>v.playbackRate=Number($('speed').value)
$('seek').oninput=()=>v.currentTime=Number($('seek').value)
$('reset').onclick=reset
for(const id of ['kind','threshold','filter'])$(id).onchange=()=>{dirty=true;report()}
$('save').onclick=()=>{
 report()
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify({clip:$('name').textContent,zone,seconds:Number($('threshold').value),kind:$('kind').value,summary:$('brief').textContent,findings:sceneSummary(samples,events,v.duration),sampled:samples.size,events},null,2)],{type:'application/json'}))
 a.download='scene-activity.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500)
}
v.onloadedmetadata=()=>{dirty=true;layout();$('seek').max=v.duration;v.playbackRate=Number($('speed').value)}
v.onplay=()=>say('play','Pause')
v.onpause=()=>{if(!v.ended)stopReel();say('play','▶ Play');report()}
v.onseeking=()=>{if(!scanning)invalidate()}
v.onerror=()=>{if(scanning)finish(false);status('Cannot decode video. Try H.264 MP4.')}
new ResizeObserver(layout).observe(v)
if(v.readyState>=1)v.onloadedmetadata()
if(v.requestVideoFrameCallback){
 const frame=()=>{paints.push(performance.now());v.requestVideoFrameCallback(frame)}
 v.requestVideoFrameCallback(frame)
}
setInterval(()=>{
 const cutoff=performance.now()-2000
 ticks=ticks.filter(t=>t>cutoff);paints=paints.filter(t=>t>cutoff)
 say('rate',(v.requestVideoFrameCallback?(paints.length/2)+' fps · ':'')+(ticks.length/2)+' scans/s')
 report()
},500)
setInterval(()=>{
 $('needle').style.left=(100*v.currentTime/(v.duration||1))+'%'
 $('seek').value=v.currentTime
 say('stamp',time(v.currentTime)+' / '+time(v.duration||0))
 if(last>=0&&v.currentTime-last>.8&&boxes.length){boxes=[];paint();say('tags','Updating…')}
 scan()
},70)
let asked='',scanning=false,position=0,total=0,restore=0,scanTimer
$('ask').onsubmit=e=>{
 e.preventDefault()
 asked=$('question').value.toLowerCase().trim()||'tell me what happened'
 if(/what happened|summar/.test(asked)&&sceneSummary(samples,events,v.duration).coverage<99.99&&!scanning&&ready&&v.duration>0){
  $('full').click()
 }
 dirty=true;report()
}
function finish(done){
 clearTimeout(scanTimer)
 scanning=false
 for(const k of ['sample','choose','play','reset','seek','draw'])$(k).disabled=false
 $('meter').hidden=true
 say('full','Scan full video')
 say('progress',done?'Scan complete':'Partial scan · review available samples')
 v.currentTime=restore
 invalidate();dirty=true;report()
}
function advance(){
 clearTimeout(scanTimer)
 const target=Math.min(position*.5+.25,Math.max(0,v.duration-.01))
 const t0=performance.now()
 v.currentTime=target
 function wait(){
  if(!scanning)return
  if(performance.now()-t0>20000){finish(false);return}
  if(v.seeking||busy||v.readyState<2){scanTimer=setTimeout(wait,40);return}
  last=-1
  scanTimer=setTimeout(()=>finish(false),30000)
  scan(true)
 }
 scanTimer=setTimeout(wait,35)
}
$('full').onclick=()=>{
 if(scanning){finish(false);return}
 if(!ready||!Number.isFinite(v.duration)||v.duration<=0){status('Wait for the video to load.');return}
 stopReel();restore=v.currentTime
 v.pause();draw(false);invalidate();asked=$('question').value.toLowerCase().trim()
 scanning=true;position=0;total=Math.ceil(v.duration*2)
 for(const k of ['sample','choose','play','reset','seek','draw'])$(k).disabled=true
 $('meter').hidden=false;$('meter').max=total;$('meter').value=0
 say('full','Stop scan');advance()
}
try{
 worker=new Worker('detect.js');worker.onmessage=readyFrame;worker.onerror=fail;worker.postMessage({init:true})
}catch{fail()}
let reel=[],playingReel=-1,playedTo=0,queryTime=null
function jumpTo(t){
 if(scanning||!Number.isFinite(t))return
 stopReel();v.pause();v.currentTime=t
 $('stage').scrollIntoView({block:'center',behavior:'smooth'})
}
function stopReel(){
 playingReel=-1
 say('reel','▶ Highlights')
}
function playChapter(i){
 if(!reel[i]){v.pause();stopReel();return}
 playingReel=i
 playedTo=reel[i].end
 say('reel','Stop · '+(i+1)+' / '+reel.length)
 v.currentTime=reel[i].start
 v.play().catch(stopReel)
}
$('reel').onclick=()=>{
 if(playingReel>=0){stopReel();v.pause();return}
 playChapter(0)
}
v.addEventListener('timeupdate',()=>{
 if(playingReel>=0&&!v.seeking&&!v.paused&&v.currentTime>=playedTo-.08)playChapter(playingReel+1)
})
v.addEventListener('ended',stopReel)
$('queryJump').onclick=()=>jumpTo(queryTime)
function updateChapters(summary){
 if(playingReel<0)reel=Number.isFinite(v.duration)?chapters(summary,events,v.duration):[]
 $('reel').disabled=scanning||!reel.length
 const cards=$('chapters')
 cards.replaceChildren()
 for(const c of reel){
  const b=document.createElement('button')
  b.disabled=scanning
  const stamp=document.createElement('span')
  stamp.className='mono';stamp.textContent=time(c.t)
  const body=document.createElement('div'),title=document.createElement('b'),detail=document.createElement('small')
  title.textContent=c.label;detail.textContent=c.note
  body.append(title,detail);b.append(stamp,body);b.onclick=()=>jumpTo(c.t)
  cards.append(b)
 }
 if(!reel.length)say('chapters','No highlights detected yet.')
 const response=asked?queryFootage(asked,summary,events,samples,v.duration):null
 queryTime=response?.t
 $('queryJump').hidden=!Number.isFinite(queryTime)||scanning
 if(response)say('answer',(summary.coverage<99.99?'Partial view. ':'')+response.answer)
}
function seedDemo(){
 if(currentURL)return
 for(const item of sampleFrames)samples.set(Math.floor(item.t*10),item)
 dirty=true;report()
}
seedDemo()
