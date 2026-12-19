const $=id=>document.getElementById(id),v=$('v'),layer=$('layer')
const say=(id,value)=>$(id).textContent=value
const time=t=>[Math.floor(t/60),Math.floor(t%60)].map(x=>String(x).padStart(2,'0')).join(':')
const detailCanvas=document.createElement('canvas'),detailCtx=detailCanvas.getContext('2d',{willReadFrequently:true})
const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d',{willReadFrequently:true})
canvas.width=canvas.height=416
let machineOnly=location.hash==='#machine', importedReport=null
const showEvidence=auditPanel()
const demoGestures=gestureEvents(sampleMotion,sampleMotion.duration)
const demoPairs=pairEvents(sampleMotion,sampleReview.video_sha256,sampleReview.duration)
function evidenceReport(){return importedReport||(!currentURL?sampleMotion:null)}
$('autoOnly').onclick=()=>{
 machineOnly=!machineOnly
 studio?.reset();dirty=true;report();paint()
}
$('rawAnalysis').onclick=()=>{
 const raw=evidenceReport()
 if(!raw)return
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(raw)],{type:'application/json'}))
 a.download='evidence-'+raw.video_sha256.slice(0,12)+'.json';a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
let scanWindowCount=0,boxTime=-1,gpuEvents=[],scanEvents=[],gpuTracks=null,videoGeneration=0
let worker,ready=false,busy=false,epoch=0,last=-1,previous,boxes=[],zone=null,drawing=false,anchor=null
let displayTracks=null
$('bridgeGaps').onchange=()=>{
 displayTracks=null
 if($('bridgeGaps').checked&&importedReport?.tracks?.length){
  const step=reportCadence(importedReport)
  displayTracks=playbackTracks([],step,continuousTracks(importTracks(importedReport,v.duration),step))
  if(!visible)$('show').click()
 }
 paint()
}
function resetDisplayTracks(enabled=false){
 displayTracks=null
 $('bridgeGaps').checked=false
 $('gapOption').hidden=!enabled
}
let studio=null
let currentURL,visible=false,samples=new Map(),events=[],ticks=[],paints=[],pending=null,dirty=true
const decisions=new Map()
let focus=null,until=0,priorSpeed=1,inspectionActive=false
function reviewKey(e){if(e.kind==='armsOpen')return e.id;return [e.kind||'pair',e.start,Math.round(e.x*20),Math.round(e.y*20)].join('-')}
function reviewedEvents(){
 const result=[...decisions.values()].filter(e=>e.confirmed)
 if(!currentURL&&!machineOnly&&!result.some(e=>e.kind==='handshake'&&Math.abs(e.t-4.1)<2))result.push({t:4.1,x:.53,y:.38,detail:'Reviewed sample · Two people shake hands beside the green sign around 00:04.'})
 if(!currentURL&&!machineOnly&&!result.some(e=>e.kind==='handshake'&&Math.abs(e.t-17.2)<1))
  result.push({kind:'handshake',t:17.2,x:.59,y:.45,label:'Second handshake',detail:'Reviewed sample · At 00:17.2, the man in jeans and the man in the striped top briefly clasp hands to the right of the sign.'})
 return result.sort((a,b)=>a.t-b.t)
}
let motionCache=null,arms=typeof sampleArms!=="undefined"?sampleArms:[]
function motionReport(frames,rules){
 const mode=$('motionView').value||'combined'
 const key=mode==='base'?'base':'reviewed'
 const tracked=(mode==='combined'||mode==='tracked')&&typeof associate==='function'
 if(typeof MotionTCN==='undefined'||typeof motionWeights==='undefined')
  return {neural:[],candidates:rules,model:'unavailable'}
 if(!motionCache||motionCache.key!==key||motionCache.tracked!==tracked){
  const regular=MotionTCN.regularize(frames)
  const linked=byteTrack(regular)
  const sequence=!tracked?frames:trackerMode()?linked.map(f=>({...f,boxes:f.boxes.filter(b=>b.label==='person')})):associate(regular)
  const hits=MotionTCN.detect(sequence,motionWeights[key])
  const evidence=trackEvidence(linked)
  const ranked=rankPose(linked,evidence.filter(e=>e.kind==='wrists'),poseWeights)
  motionCache={key,tracked,linked,evidence,ranked,hits:tracked?checkTurns(sequence,hits):hits}
 }
 const neural=motionCache.hits
 const extra=mode==='combined'&&!trackerMode()&&typeof extraMotion==='function'?
  (motionCache.extra??=extraMotion(MotionTCN.regularize(frames),[...rules,...neural],associate,MotionTCN,motionWeights[key])):[]
 const candidates=mode==='rules'?rules:mode==='combined'?MotionTCN.merge(rules,neural).concat(extra).sort((a,b)=>a.start-b.start):neural
 const evidence=motionCache.evidence
 if(modelFiles.pose)arms=motionCache.ranked
 return {neural,candidates,model:key,tracked,recovered:extra.length,evidence}
}
function currentBrief(){
 const reviewed=reviewedEvents()
 const result=sceneSummary(samples,events,v.duration,reviewed)
 result.details=repeatedItems([...samples.values()].sort((a,b)=>a.t-b.t))
 result.objects=currentURL||machineOnly?'':'Reviewed sample · At 00:04 one person holds what looks like rolled white paper. A pedestrian in red and navy carries a flat white sheet.'
 if((currentURL||machineOnly)&&result.details.length){
  const kinds=[...new Set(result.details.map(d=>d.shape))]
  result.objects='Review '+kinds.join(' and ')+' white shapes near people. Material uncertain.'
 }
 if(result.objects)result.summary+=' '+result.objects
 const rules=result.encounters
 const frames=[...samples.values()].sort((a,b)=>a.t-b.t)
 Object.assign(result,motionReport(frames,rules))
 result.encounters=rules.filter(e=>!decisions.has(reviewKey(e)))
 if(!reviewed.length&&rules.length){
  result.summary=result.summary.replace(/^Two person boxes.*?Review for interaction. ?/,'')
  const nearby=result.encounters.find(e=>!e.kind)
  if(nearby)result.summary+=' Possible interaction near '+time(nearby.start)+'. Review the footage.'
 }
 result.timeline=reviewTimeline(result.candidates.filter(e=>!decisions.has(reviewKey(e))),
  arms.filter(e=>!decisions.has(reviewKey(e))),reviewed,($('motionView').value||'combined')==='combined')
 result.timeline=result.timeline.filter(item=>!(item.kind==='separation'&&reviewed.some(r=>
  (!r.kind||r.kind==='handshake')&&Math.abs(item.t-r.t)<.6)))
 if(result.timeline.length){
  result.summary+=' Review '+new Intl.ListFormat('en').format(result.timeline.map(i=>i.detail))+'.'
  if(result.timeline.some(i=>i.kind==='wrists'))result.summary+=' Wrist proximity alone cannot verify contact or a transfer.'
 }
 result.temporal=scanEvents
 if(scanWindowCount&&!scanEvents.length)result.summary+=' No whole-frame action passed the cutoff in '+scanWindowCount+' windows.'
 if(scanEvents.length)result.summary+=' Experimental scan flagged '+scanEvents.slice(0,3).map(e=>e.title.toLowerCase()+' at '+e.t.toFixed(1)+'s').join(', ')+'. Check the footage.'
 const reviewedGPU=(!currentURL&&machineOnly&&!importedReport)?demoPairs:gpuEvents
 result.gestures=(!currentURL&&!importedReport?demoGestures:gpuEvents).filter(e=>e.kind==='armsOpen'&&!decisions.has(reviewKey(e)))
 const salient=result.gestures.filter(e=>e.salient)
 if(salient.length)result.summary+=' Review '+salient.slice(0,3).map(e=>e.title.toLowerCase()+' at '+e.t.toFixed(1)+'s').join(', ')+'.'
 result.pairReview=(!currentURL&&!machineOnly?[]:reviewedGPU).filter(e=>e.kind==='handshake'&&!decisions.has(reviewKey(e)))
 result.evidence=[...(result.evidence||[]),...gpuEvents.filter(e=>e.kind==='transferReview'&&!decisions.has(reviewKey(e)))]
 result.contacts=contactWindows(result.candidates,arms,frames).filter(e=>!decisions.has(reviewKey(e))&&
  !reviewed.concat(result.pairReview).some(r=>(!r.kind||r.kind==='handshake')&&Math.abs(r.t-e.t)<.7&&Math.hypot(r.x-e.x,r.y-e.y)<.12))
 if(result.contacts.length)result.summary+=' A close pass coincides with a reach at '+result.contacts[0].t.toFixed(1)+'s. Check for contact.'
 const likely=result.pairReview.filter(e=>!e.conflict&&!(e.votes<2))
 if(likely.length)result.summary+=' Possible handshake near '+time(likely[0].t)+'. Review the highlighted pair.'
 const disputed=result.pairReview.find(e=>e.conflict&&e.gap<=.12)
 if(disputed){
  const primary=disputed.primary==='push'?'“push”':'the primary label'
  result.summary+=' At '+disputed.t.toFixed(1)+'s '+primary+' conflicts with three handshake votes. Check the pair.'
 }
 else if(likely.length<result.pairReview.length)result.summary+=' Contact is unclear and remains in the review queue.'
 const raw=evidenceReport()
 if(motionCache&&(motionCache.contextSource!==raw||!motionCache.context)){
  motionCache.contextSource=raw
  motionCache.signalTracks=signalTracks(raw,motionCache.linked)
  motionCache.context=sceneSignals(raw,motionCache.signalTracks)
 }
 result.signals=motionCache?.context||[]
 const changes=result.signals.filter(e=>e.kind==='object'||e.kind==='arc')
 if(changes.length)result.summary+=' Check '+changes.slice(0,3).map(e=>e.title+' at '+e.t.toFixed(1)+'s').join(', ')+'.'
 const transfer=result.evidence?.find(e=>e.kind==='transferReview')
 if(transfer)result.summary+=' Review a possible change of holder for '+transfer.label+' at '+transfer.t.toFixed(1)+'s. Transfer unverified.'
 return result
}
function status(msg){say('load',msg);if(/unavailable|cannot|could not/i.test(msg))$('toolbox').open=$('analysis').open=true}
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
 studio?.paint()
 if(!visible)return
 for(const b of studio?.tracked()??boxes){
  if($('layerSelect').value==='person'&&b.label!=='person')continue
  if($('layerSelect').value==='vehicle'&&!['truck','motorcycle','car','bus'].includes(b.label))continue
  const el=rect(b,'box'),label=document.createElement('span')
  el.style.setProperty('--c',b.label==='person'?'#c1f871':'#79ddff')
  if(b.weak)el.style.borderStyle='dashed'
  label.textContent=b.estimated?'P'+String(b.trackId).padStart(2,'0')+' · estimated':(b.label==='person'&&Number.isInteger(b.trackId)?'P'+String(b.trackId).padStart(2,'0'):b.label)+(b.weak?' · weak ':' ')+Math.round(b.score*100)+'%'
  if(b.x>.7)label.style.cssText='right:0;left:auto'
  if(b.y*layer.clientHeight<18)label.style.top='0'
  el.append(label)
 }
}
function scan(force=false){
 if(scanning&&!force)return
 if(!force&&!currentURL&&engineName==='nano'&&!modelFiles.pose&&samples.size>=40&&!zone)return
 if(inspectionActive||!ready||busy||v.seeking||v.readyState<2||drawing||Math.abs(v.currentTime-last)<.12)return
 const side=canvas.width
 const scale=side/Math.max(v.videoWidth,v.videoHeight),w=Math.round(v.videoWidth*scale),h=Math.round(v.videoHeight*scale)
 ctx.fillStyle=engineName==='yolo'?'#727272':'black';ctx.fillRect(0,0,side,side)
 ctx.drawImage(v,(side-w)/2,(side-h)/2,w,h)
 const pixels=ctx.getImageData(0,0,side,side).data
 const gray=[]
 for(let y=8;y<side;y+=16)for(let x=8;x<side;x+=16){
  if(Math.abs(x-side/2)<w/2&&Math.abs(y-side/2)<h/2)gray.push(pixels[(side*y+x)*4+1])
 }
 const t=scanning?Math.min(position*.5+.25,v.duration-.001):v.currentTime
 let cut=false
 if(previous&&previous.t<t&&t-previous.t<1.5){
  const delta=gray.map((n,i)=>n-previous.gray[i])
  const mean=delta.reduce((a,b)=>a+b,0)/delta.length
  cut=delta.filter(n=>Math.abs(n-mean)>35).length>delta.length*.48
 }
 previous={gray,t};pending={t,cut};last=t;busy=true
 const factor=Math.min(1,960/Math.max(v.videoWidth,v.videoHeight))
 const dw=Math.round(v.videoWidth*factor),dh=Math.round(v.videoHeight*factor)
 if(detailCanvas.width!==dw||detailCanvas.height!==dh){detailCanvas.width=dw;detailCanvas.height=dh}
 detailCtx.drawImage(v,0,0,dw,dh)
 const task={id:epoch,t,pixels,w,h}
 if(modelFiles.pose){
  const target=worker
  createImageBitmap(detailCanvas).then(bitmap=>{
   if(target===worker)target.postMessage({...task,bitmap},[pixels.buffer,bitmap])
   else bitmap.close()
  }).catch(fail)
 }else worker.postMessage(task,[pixels.buffer])
}
function readyFrame({data}){
 busy=false
 if(data.error)return fail()
 if(data.ready){ready=true;$('full').disabled=false;status('Detector ready · Tap Play or choose a video. Local unless you send a GPU scan.');scan();return}
 if(data.id!==epoch)return
 ticks.push(performance.now())
 if(inspectionActive)return
 const {width,height}=detailCanvas
 const item={...pending,boxes:data.boxes,support:data.support||[],items:smallItems(detailCtx.getImageData(0,0,width,height).data,width,height,data.boxes)}
 motionCache=null; samples.set(Math.floor(item.t*10),item)
 dirty=true
 studio?.thumbnail(item.t)
 if(scanning){
  position++
  $('meter').value=position
  say('quickScan','Stop · '+Math.round(position/total*100)+'%');say('progress',position+' / '+total+' frames')
  if(position>=total)finish(true)
  else advance()
  return
 }
 if(Math.abs(v.currentTime-data.t)<.8){
  boxTime=data.t;boxes=data.boxes;paint()
  say('tags',[...new Set(boxes.map(b=>b.label))].map(k=>k+' × '+boxes.filter(b=>b.label===k).length).join('   ·   ')||'No supported objects detected')
 }
}
function report(){
 if(!dirty)return
 dirty=false
 const limit=Math.min(600,Math.max(0,Number($('threshold').value)||0))
 events=summarize(samples,zone,limit,$('kind').value)
 activityRibbon($('ribbon'),samples,v.duration,events)
 const raw=evidenceReport()
 showEvidence(raw)
 $('auditBar').hidden=!raw
 $('rawAnalysis').hidden=!raw
 $('autoOnly').hidden=!!currentURL
 $('autoOnly').setAttribute('aria-pressed',machineOnly)
 say('autoOnly',machineOnly?'Show sample notes':'Hide sample notes')
 say('trackStats',raw?(raw.tracks?.length||0)+' track samples · '+raw.candidates.length+' pair windows · '+(raw.gestures?.length||0)+' gesture candidates':'')
 const summary=currentBrief()
 $('signalPanel').hidden=!summary.signals.length
 say('signalCount',summary.signals.length+' to review')
 const signalRows=$('signalRows')
 signalRows.replaceChildren()
 for(const e of summary.signals.slice(0,60)){
  const b=document.createElement('button')
  for(const [tag,value] of [['time',e.t.toFixed(1)+'s'],['b',e.title],['span',e.reason]]){
   const node=document.createElement(tag)
   node.textContent=value;b.append(node)
  }
  b.disabled=scanning;b.onclick=()=>studio.audit(e);signalRows.append(b)
 }
 if(summary.signals.length>60)say('signalCount','First 60 of '+summary.signals.length+' · export for all')
 say('brief',summary.summary)
 studio?.render(summary)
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
 interactionList(summary)
 armList()
 say('itemsText',summary.objects||'No repeated bright shapes found yet.')
 $('items').replaceChildren()
 for(const hit of summary.details.slice(0,12)){
  const b=document.createElement('button')
  b.textContent=hit.shape+' · '+hit.start.toFixed(1)+'s'
  b.disabled=scanning
  b.onclick=()=>{
   focus={...hit,end:hit.start+1.25,object:true,scale:.13,key:'shape'+hit.start}
   focus.x=hit.originX;focus.y=hit.originY
   inspectPair()
  }
  $('items').append(b)
 }
 const mode=$('filter').value
 const list=$('timeline');list.replaceChildren()
 const shown=events.filter(e=>mode==='all'||(mode==='alerts'?e.alert:e.cut)).reverse()
 for(const e of shown.slice(0,100)){
  const button=document.createElement('button')
  button.textContent=(e.alert?'Zone · ':'')+e.label
  if(e.alert)button.className='warn'
  const line=document.createElement('span');line.className='mono dim'
  line.textContent=time(e.start)+' – '+time(e.end)+'   /   '+e.n+' samples'
  button.append(line);button.onclick=()=>{if(scanning)return;stopReel();v.pause();studio?.event(e);v.currentTime=e.start;$('stage').scrollIntoView({block:'center',behavior:'smooth'})}
  list.append(button)
 }
 if(!shown.length)list.textContent='No matching intervals'
 if(shown.length>100)list.append('Latest 100 shown. Export for all events.')
}
function invalidate(){
 epoch++;last=-1;previous=null;boxes=[];ticks=[];paints=[];paint();say('tags','')
}
function reset(){
 videoGeneration++;resetDisplayTracks();if(typeof reviewDesk!=="undefined")reviewDesk.clear();if(typeof clearEnsemble==='function')clearEnsemble();importedReport=null;gpuTracks=null;gpuEvents=[];scanEvents=[];$('pairFile').value='';say('pairNote','');stopLookup();promptRows=[];say('promptNote','');studio?.reset()
 arms=!currentURL&&typeof sampleArms!=='undefined'?sampleArms:[];$('armFile').value='';say('armNote','')
 stopInspect();decisions.clear();say('missState','');focus=null;$('inspect').hidden=true
 stopReel()
 asked="";say("answer","");motionCache=null;samples.clear();invalidate();dirty=true;report()
}
function load(src,name){
 $('crop').pause();$('contact').open=false;$('contact').hidden=src.startsWith('blob:')
 $('question').value='';say('progress','Two samples per second')
 stopReel();v.pause();if(currentURL)URL.revokeObjectURL(currentURL)
 currentURL=src.startsWith('blob:')?src:null
 zone=null;draw(false);reset();say('name',name);v.src=src;v.load()
 say('provenance',engineName+' · '+backend+' · local session')
 if(!currentURL&&engineName==='nano'&&!modelFiles.pose)seedDemo()
 studio?.loaded()
}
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
layer.onpointerdown=e=>{if(studio?.place(e))return;if(drawing){anchor=point(e);layer.setPointerCapture(e.pointerId)}}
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
$('draw').onclick=()=>{v.pause();studio?.cancel();draw(!drawing);if(drawing)$('stage').scrollIntoView({block:'center'})}
$('clear').onclick=()=>{zone=null;draw(false);paint();dirty=true}
$('show').onclick=()=>{visible=!visible;$('show').setAttribute('aria-pressed',visible);$('show').classList.toggle('active',visible);say('show',visible?'Tracks on':'Tracks off');paint()}
$('choose').onclick=()=>$('file').click()
$('file').onchange=e=>{const f=e.target.files[0];if(f){localFile=f;load(URL.createObjectURL(f),f.name)};e.target.value=''}
$('sample').onclick=()=>{localFile=null;load('sample.mp4','Campus crossing · 20s')}
$('play').onclick=()=>{draw(false);if(v.paused)v.play().catch(()=>status('Could not play this file. Try H.264 MP4.'));else v.pause()}
$('speed').onchange=()=>v.playbackRate=Number($('speed').value)
$('layerSelect').onchange=()=>{if(!visible)$('show').click();else paint()}
$('seek').oninput=()=>{
 stopInspect();stopReel()
 v.currentTime=Number($('seek').value)
 studio?.clock()
}
$('reset').onclick=reset
for(const id of ['kind','threshold','filter'])$(id).onchange=()=>{dirty=true;report()}
async function videoHash(file){
  const blob=file||await (await fetch('sample.mp4')).blob()
  const hash=await hashwasm.createSHA256()
  hash.init()
  for(let n=0;n<blob.size;n+=4194304)hash.update(new Uint8Array(await blob.slice(n,n+4194304).arrayBuffer()))
  return hash.digest('hex')
}
function applyPairs(parsed,sha){
  const matches=pairEvents(parsed,sha,v.duration)
  const linked=importTracks(parsed,v.duration)
  const changes=transferEvents(parsed,v.duration)
  const gestures=gestureEvents(parsed,v.duration)
  const step=reportCadence(parsed)
  gpuTracks=linked.length?playbackTracks([],step,linked):null
  resetDisplayTracks(linked.length>0&&step<=.25)
  importedReport=parsed
  reviewDesk.load(parsed)
  gpuEvents=[...matches,...changes,...gestures].sort((a,b)=>a.t-b.t)
  paint()
  const unclear=matches.filter(e=>e.conflict||e.votes<2).length
  say('pairNote',(matches.length-unclear)+' possible handshakes · '+unclear+' unclear contacts · '+changes.length+' changes of holder · '+gestures.length+' gesture candidates.')
}
$('pairFile').onchange=async event=>{
 const inputReport=event.target.files[0],file=localFile,generation=videoGeneration
 if(!inputReport)return
 try{
  if(inputReport.size>32000000)throw Error()
  const parsed=JSON.parse(await inputReport.text())
  const sha=await videoHash(file)
  if(file!==localFile||generation!==videoGeneration)return
  if(parsed?.schema==='temporal-scan-v1'){
   applyScan(parsed,sha,'Imported report')
   say('pairNote',scanEvents.length+' experimental action candidates. Review in the timeline.')
   dirty=true;report()
   if(scanEvents.length)studio.audit(scanEvents[0])
   return
  }
  applyPairs(parsed,sha)
  showPairs(parsed.candidates)
  say('trackHealth',trackHealth(parsed))
  if(modelReport)modelReport.pairs=parsed
  dirty=true;report();if(gpuEvents.length)studio.query(gpuEvents[0].t)
 }catch{say('pairNote','Could not match the GPU report to this video.')}
}
$('save').onclick=async()=>{
 const file=localFile
 let video_sha256
 try{video_sha256=await videoHash(file)}catch{return status('Could not hash this video for export.')}
 if(file!==localFile)return status('Video changed. Export again.')
 report()
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify({video_sha256,engineName,backend,tracker:$('tracker').value,promptRows,clip:$('name').textContent,zone,seconds:Number($('threshold').value),kind:$('kind').value,summary:$('brief').textContent,findings:currentBrief(),duration:v.duration,armCandidates:arms,poseFrames:MotionTCN.regularize([...samples.values()].sort((a,b)=>a.t-b.t)).map(f=>({t:f.t,cut:f.cut,boxes:f.boxes.filter(b=>b.label==='person')})),sampled:samples.size,reviews:reviewExamples(),regressions:reviewDesk.examples(),events},null,2)],{type:'application/json'}))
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
 const frame=(_,meta)=>{studio?.clock(meta.mediaTime);paints.push(performance.now());v.requestVideoFrameCallback(frame)}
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
 if(!v.requestVideoFrameCallback||v.paused)studio?.clock()
 say('stamp',time(v.currentTime)+' / '+time(v.duration||0))
 if(last>=0&&v.currentTime-last>.8&&boxes.length){boxes=[];paint();say('tags','Updating…')}
 scan()
},70)
let asked='',scanning=false,position=0,total=0,restore=0,scanTimer
$('ask').onsubmit=e=>{
 e.preventDefault()
 asked=$('question').value.toLowerCase().trim()||'tell me what happened'
 if(/what happened|summar/.test(asked)&&currentBrief().coverage<99.99&&!scanning&&ready&&v.duration>0){
  $('full').click()
 }
 dirty=true;report()
}
function finish(done){
 clearTimeout(scanTimer)
 scanning=false
 for(const k of ['sample','choose','play','reset','seek','draw'])$(k).disabled=false
 $('meter').hidden=true
 say('full','Scan full video');say('quickScan','Scan video')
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
 studio?.cancel();stopInspect();stopReel();restore=v.currentTime
 v.pause();draw(false);invalidate();asked=$('question').value.toLowerCase().trim()
 scanning=true;position=0;total=Math.ceil(v.duration*2)
 for(const k of ['sample','choose','play','reset','seek','draw'])$(k).disabled=true
 $('analysis').open=true;
 $('meter').hidden=false;$('meter').max=total;$('meter').value=0
 say('quickScan','Stop scan');say('full','Stop scan');advance()
}
try{
 setupModels();startDetector()
}catch{fail()}
let reel=[],playingReel=-1,playedTo=0,queryTime=null
function jumpTo(t){
 stopInspect()
 if(scanning||!Number.isFinite(t))return
 stopReel();v.pause();v.currentTime=t
 $('stage').scrollIntoView({block:'center',behavior:'smooth'})
}
function stopReel(){
 playingReel=-1
 say('reel','Play highlights')
}
function playChapter(i){
 stopInspect()
 if(!reel[i]){v.pause();stopReel();return}
 playingReel=i
 playedTo=reel[i].end
 say('reel','Stop · '+(i+1)+' / '+reel.length)
 v.currentTime=reel[i].start
 studio?.chapter(reel[i].t,reel[i].kind);dirty=true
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
$('queryJump').onclick=()=>studio?studio.query(queryTime,/shak|shook/.test(asked)?'handshake':undefined):jumpTo(queryTime)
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
  body.append(title,detail);b.append(stamp,body);b.onclick=()=>studio?studio.query(c.t,c.kind):jumpTo(c.t)
  cards.append(b)
 }
 if(!reel.length)say('chapters','No highlights detected yet.')
 const queryScene=routeKind(asked)?{...summary,encounters:summary.candidates.filter(e=>!decisions.has(reviewKey(e)))}:summary
 let response=asked?queryFootage(asked,queryScene,events,samples,v.duration):null
 if(/size change|closer to the camera|toward the camera/.test(asked)){
  const peak=summary.candidates.find(e=>e.kind==='sizePeak'&&!decisions.has(reviewKey(e)))
  response={answer:peak?'Apparent size rises and falls near '+time(peak.t)+'. Check posture and camera motion.':'No pending size change in this review mode.',t:peak?.t}
 }
 if(/wrist|arm movement|reach(ed|ing)? toward/.test(asked)){
  const priority=arms.filter(e=>armPriority(e)&&!decisions.has(reviewKey(e)))
  response={answer:!arms.length?'No arm estimates loaded.':priority.length?
   'Review '+priority.slice(0,5).map(e=>armLabel(e).toLowerCase()+' at '+e.t.toFixed(1)+'s').join(', ')+'. Contact remains unverified.':
   'No pending priority arm movements. Moving events can be missed.',t:priority[0]?.t}
 }
 if(/hand.?off|exchang|transfer/.test(asked)){
  const e=summary.evidence?.find(e=>e.kind==='transferReview')
  response={answer:e?'Possible change of holder for '+e.label+' near '+time(e.t)+'. Check who held it before and after. Transfer unverified.':'No tracked change of holder flagged. Occlusion or missed objects can hide a transfer.',t:e?.t}
 }
 if(/hand.?shak|shook hands/.test(asked)&&summary.pairReview?.length){
  const e=summary.pairReview.find(hit=>!hit.conflict&&!(hit.votes<2))||summary.pairReview[0]
  response={answer:(e.conflict||e.votes<2?'No consistent handshake evidence. Check unclear contact near ':'Possible handshake near ')+time(e.t)+'. Review the pair to verify contact.',t:e.t}
 }
 if(/shak|shook hands/.test(asked)){
  const known=summary.reviewed.filter(e=>!e.kind||e.kind==='handshake')
  const second=/second|2nd|#2/.test(asked)
  if(second&&known[1])response={answer:known[1].detail,t:known[1].t}
  else if(second&&summary.pairReview[1])response={answer:'Check the second candidate at '+summary.pairReview[1].t.toFixed(1)+'s. '+(summary.pairReview[1].conflict?'The model views disagree. ':'')+'Contact is unverified.',t:summary.pairReview[1].t}
  else if(second)response={answer:'A second handshake has not been verified.',t:summary.contacts[0]?.t}
  else if(known.length>1)response={answer:known.length+' reviewed handshakes at '+known.map(e=>e.t.toFixed(1)+'s').join(' and ')+'. '+known[1].detail,t:known[0].t}
  else if(!known.length&&summary.pairReview.length>1){
   const hits=summary.pairReview
   response={answer:'Review '+hits.length+' possible contacts. '+hits.slice(0,6).map(e=>e.t.toFixed(1)+'s · '+(e.conflict?'conflicting views':e.votes===3?'three views favor a handshake':'uncertain contact')).join('. ')+'.',t:hits[0].t}
  }
  else if(!known.length&&!summary.pairReview.length&&summary.contacts.length)response={answer:'Possible contact at '+summary.contacts[0].t.toFixed(1)+'s. A reach coincides with a close pass. Check the clip.',t:summary.contacts[0].t}
 }
 if(/arm spread|arms? open|gesture|what what|spread.*(hands|arms)|arm movement/.test(asked)&&summary.gestures.length){
  const hits=summary.gestures.filter(e=>e.salient)
  response={answer:hits.length?'Check '+hits.map(e=>e.title.toLowerCase()+' at '+e.peaks.map(p=>p.toFixed(1)+'s').join(' and ')).join(', ')+'. The motion does not establish intent.':'Only low-priority arm motions were flagged.',t:hits[0]?.t}
 }
 const signal=asked&&signalQuery(asked,summary)
 if(signal)response=signal
 queryTime=response?.t
 $('queryJump').hidden=!Number.isFinite(queryTime)||scanning
 if(response)say('answer',(summary.coverage<99.99?'Partial view. ':'')+response.answer)
}
function seedDemo(){
 motionCache=null
 if(currentURL)return
 arms=typeof sampleArms!=='undefined'?sampleArms:[]
 for(const [i,item] of sampleFrames.entries())samples.set(Math.floor(item.t*10),{...item,items:sampleItems[i]})
 dirty=true;report()
}
seedDemo()

$('contact').ontoggle=()=>{
 if($('contact').open)v.pause()
 else $('crop').pause()
}
if(location.hash==='#handshake'){
 $('toolbox').open=true;$('advanced').open=true
 $('contact').open=true
 $('contact').scrollIntoView({block:'center'})
}

$('play').addEventListener('click',()=>{if(v.paused)stopInspect()})
function stopInspect(){
 if(!inspectionActive)return
 inspectionActive=false;v.playbackRate=priorSpeed
}
function interactionList(s,offset=0){
 const list=$('pairs');list.replaceChildren()
 say('pairCount',s.candidates.length+' candidate windows')
 say('motionStatus',s.model==='unavailable'?'Model unavailable · showing rules':(s.recovered?s.recovered+' additional movement checks · ':'')+s.neural.length+(s.tracked?' tracked model flags · ':' model flags · ')+(s.model==='base'?'Simulated paths only':'Trained with 12 additional reviews')+'. Model-only flags require confirmation before entering the summary.')
 for(const hit of s.candidates.slice(offset,offset+24)){
  const button=document.createElement('button')
  const key=reviewKey(hit)
  button.textContent=(decisions.has(key)?(decisions.get(key).confirmed?'✓ ':'× '):'')+({sizePeak:'Size change',return:'Double-back',approach:'Approach',separation:'Close pass'}[hit.kind]||'Nearby')+' · '+(hit.t??hit.start).toFixed(1)+'s'
  button.disabled=scanning
  if(hit.source)button.textContent+=' · '+hit.source
  if(hit.turnEvidence)button.textContent+=' · '+(hit.turnEvidence==='supported'?'Path reversed':'Check path')
  button.onclick=()=>{focus={...hit,key};inspectPair()}
  list.append(button)
 }
 for(const [label,next] of [['Previous',offset-24],['Next',offset+24]]){
  if(next<0||next>=s.candidates.length)continue
  const button=document.createElement('button')
  button.textContent=label
  button.onclick=()=>interactionList(s,next)
  list.append(button)
 }
}
function inspectPair(){
 if(!focus||scanning)return
 stopReel();stopInspect();v.pause()
 studio?.inspect(focus)
 $('inspect').hidden=false
 $('confirm').hidden=!!focus.object||['return','sizePeak','transferReview','armsOpen'].includes(focus.kind)
 $('motion').hidden=$('reject').hidden=!!focus.object
 $('motion').textContent='Mark '+({armsOpen:'arm spread',transferReview:'object proximity',sizePeak:'size change',wrists:'wrist proximity',reach:'reach',return:'double-back',approach:'approach',separation:'close pass'}[focus.kind]||'proximity')
 priorSpeed=v.playbackRate
 inspectionActive=true
 until=Math.min(v.duration,focus.end+(focus.kind==='approach'?2.5:1.25))
 v.currentTime=Math.max(0,focus.start-1)
 v.playbackRate=.5
 say('verdict',focus.kind==='sizePeak'?'Person appears larger and then smaller. Check for a turn, posture change or zoom.':focus.object?'Review candidate item at half speed.':'Check the movement at half speed. Review labels last for this session.')
 v.play().catch(()=>{stopInspect();say('verdict','Tap replay to try again.')})
 $('inspect').scrollIntoView({block:'center',behavior:'smooth'})
}
function drawCrop(){
 if(!inspectionActive)return
 if(!v.seeking&&v.readyState>=2){
  const w=v.videoWidth,h=v.videoHeight
  const height=Math.min(h,Math.max(.26,focus.scale*2)*h,w*340/520)
  const width=height*520/340
  const x=Math.min(w-width,Math.max(0,focus.x*w-width/2))
  const y=Math.min(h-height,Math.max(0,focus.y*h-height/2))
  $('zoom').getContext('2d').drawImage(v,x,y,width,height,0,0,520,340)
  if(v.currentTime>=until-.05||v.ended){v.pause();stopInspect()}
 }
}
setInterval(drawCrop,50)
$('replay').onclick=inspectPair
function reviewPair(confirmed,motion=false){
 if(!focus)return
 v.pause();stopInspect()
 const t=focus.t??(focus.start+focus.end)/2
 const kind=motion?(focus.kind==='transferReview'?'objectProximity':focus.kind||'proximity'):'handshake'
 const action=motion?$('motion').textContent.slice(5):'handshake'
 decisions.set(focus.key,{t,confirmed,...(focus.kind==='armsOpen'?{trackId:focus.trackId,start:focus.start,end:focus.end,salient:focus.salient,peaks:focus.peaks}:{}),kind:confirmed?kind:null,baselinePriority:focus.baselinePriority,poseFeatures:focus.poseFeatures,candidate:focus.kind||'nearby',x:focus.x,y:focus.y,scale:focus.scale,tracked:!!motionCache?.tracked,detector:focus.source||'Rule',source:'candidate',label:'Reviewed '+action,detail:confirmed?'Reviewer marked '+action+' near '+time(t)+'.':'Dismissed candidate.'})
 say('verdict',confirmed?'Saved as reviewed · '+action:'Candidate dismissed.')
 studio?.reviewed(focus.key);dirty=true;report()
}
$('motion').onclick=()=>reviewPair(true,true)
$('confirm').onclick=()=>reviewPair(true)
$('reject').onclick=()=>reviewPair(false)

// Export explicit decisions only. Unreviewed candidates are unlabeled.
function reviewExamples(){
 const frames=[...samples.values()].sort((a,b)=>a.t-b.t)
 return [...decisions.values()].map(note=>({...note,window:frames.filter(f=>Math.abs(f.t-note.t)<=3).map(f=>({
  t:f.t,cut:!!f.cut,people:f.boxes.filter(b=>b.label==='person')
 }))}))
}
$('miss').onclick=()=>{
 if(scanning||!v.readyState)return say('missState','Wait for video playback to be available.')
 v.pause()
 const t=v.currentTime,kind=$('missKind').value
 const label=$('missKind').selectedOptions[0].textContent
 const key='manual-'+kind+'-'+t.toFixed(1)
 decisions.delete(key)
 decisions.set(key,{t,kind,label,source:'manual',confirmed:true,detail:'Reviewer logged '+label.toLowerCase()+' near '+time(t)+'.'})
 say('missState',label+' logged at '+time(t)+'. Export before reset.')
 dirty=true;report()
}
$('undoMiss').onclick=()=>{
 const key=[...decisions.keys()].reverse().find(k=>k.startsWith('manual-'))
 if(key)decisions.delete(key)
 say('missState',key?'Last manual entry removed.':'No manual entry to remove.')
 dirty=true;report()
}

$('motionView').onchange=()=>{
 stopInspect();focus=null;$('inspect').hidden=true
 dirty=true;report()
}

function armPriority(e){
 return e.steady===true||e.source==='Sustained mutual reach'
}
function armLabel(e){
 if(e.source==='Sustained mutual reach')return 'Mutual reach'
 if(e.shortTrack)return 'Brief wrist proximity'
 if(e.source==='Tracked pose')return 'Tracked wrist proximity'
 return e.kind==='wrists'?'Wrists':'Reach'
}
function armList(){
 const priority=arms.filter(armPriority)
 say('armCount',arms.length?priority.length+' priority · '+arms.length+' total':'No pose report')
 $('armHits').replaceChildren();$('armOther').replaceChildren()
 for(const e of arms){
  const key=reviewKey(e),b=document.createElement('button')
  b.disabled=scanning
  b.textContent=(decisions.has(key)?(decisions.get(key).confirmed?'✓ ':'× '):'')+armLabel(e)+' · '+e.t.toFixed(1)+'s'
  b.onclick=()=>{focus={...e,key};inspectPair()}
  $(armPriority(e)?'armHits':'armOther').append(b)
 }
}
$('armFile').onchange=async ev=>{
 const file=ev.target.files[0],source=currentURL
 if(!file)return
 try{
  if(file.size>4000000)throw Error()
  const data=JSON.parse(await file.text())
  if(source!==currentURL||!Number.isFinite(v.duration))return
  if(!Number.isFinite(data.duration)||Math.abs(data.duration-v.duration)>.3||
     data.clip!==$('name').textContent||!Array.isArray(data.arms)||data.arms.length>3000||
     !data.arms.every(e=>['reach','wrists'].includes(e.kind)&&[e.x,e.y,e.scale,e.start,e.end,e.t].every(Number.isFinite)&&
       e.x>=0&&e.x<=1&&e.y>=0&&e.y<=1&&e.scale>0&&e.scale<=1&&e.start>=0&&e.start<=e.t&&e.t<=e.end&&e.end<=v.duration+.1))throw Error()
  arms=data.arms;dirty=true;report();say('armNote','Loaded pose estimates.')
 }catch{say('armNote','Check that the pose report matches this video.')}
}
