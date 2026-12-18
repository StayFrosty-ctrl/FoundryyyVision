function stopLookup(){
 lookup?.terminate();lookup=null
 say('findObject','Find in frame')
}
let poseWeights=null
let modelFiles={},engineName='nano',backend='loading',promptRows=[],lookup=null,localFile=null
const trackerMode=()=>$('tracker').value==='byte'
function startDetector(files={},cpu=false,legacy=false){
 const next=legacy?new Worker('detect.js'):new Worker('accelerated.mjs',{type:'module'})
 const old=worker
 ready=false;busy=false;$('full').disabled=true
 status('Starting local detector…')
 worker=next
 old?.terminate()
 invalidate()
 const retry=message=>{
  if(next!==worker)return
  if(scanning)finish(false)
  if(!cpu&&!legacy)return startDetector(files,true)
  if(!legacy){
   say('modelNote',message+' Restoring NanoDet.')
   return startDetector({},true,true)
  }
  fail()
 }
 next.onerror=()=>retry('Runtime unavailable.')
 next.onmessage=({data})=>{
  if(next!==worker)return
  if(data.error)return retry(data.error)
  if(data.ready){
   backend=data.backend||'compatibility'
   const changed=engineName!==(data.detector||'nano')||!!files.pose!==!!modelFiles.pose
   engineName=data.detector||'nano';modelFiles=files
   canvas.width=canvas.height=engineName==='yolo'?640:416
   if(changed){
    samples.clear();events=[];motionCache=null;arms=[];dirty=true
    if(!currentURL&&engineName==='nano'&&!files.pose)seedDemo()
   }
   say('provenance',(engineName==='nano'?'NanoDet':'YOLO11n')+' · '+backend+(files.pose?' · RTMPose-t':''))
  }
  readyFrame({data})
 }
 next.postMessage({init:true,files,cpu})
}
function setupModels(){
$('applyModels').onclick=async()=>{
 const ranking=$('poseWeights').files[0]
 let weights=null
 if(ranking){
  try{
   if(ranking.size>4096)throw Error()
   weights=JSON.parse(await ranking.text())
   if(!Array.isArray(weights)||weights.length!==19||!weights.every(v=>Number.isFinite(v)&&Math.abs(v)<1000))throw Error()
  }catch{return say('modelNote','Invalid pose ranking weights.')}
 }
 if(scanning)return
 const files={yolo:$('yoloFile').files[0],pose:$('poseFile').files[0]}
 if(files.yolo&&files.yolo.size!==10741397||files.pose&&files.pose.size>16000000)return say('modelNote','Check the model versions in Model setup.')
 poseWeights=weights;motionCache=null
 say('modelNote','Changing detectors clears scan samples. Review marks remain.')
 v.pause();stopInspect();startDetector(files)
}
$('tracker').onchange=()=>{motionCache=null;dirty=true;report()}
$('findObject').onclick=()=>{
 if(lookup)return stopLookup()
 const file=$('dinoFile').files[0],prompt=$('prompt').value.trim().toLowerCase()
 if(!file||file.size!==203824675||!/^[a-z0-9 ]{1,64}$/.test(prompt))
  return say('promptNote','Choose the specified Grounding DINO file and enter an English object name.')
 if(scanning||v.seeking||v.readyState<2)return say('promptNote','Pause on a decoded frame first.')
 v.pause()
 const input=document.createElement('canvas');input.width=input.height=800
 const c=input.getContext('2d');c.drawImage(v,0,0,800,800)
 const pixels=c.getImageData(0,0,800,800).data,t=v.currentTime
 const job=lookup=new Worker('accelerated.mjs',{type:'module'})
 say('promptNote','Checking this frame locally. This may take a minute.');say('findObject','Cancel search')
 job.onmessage=({data})=>{
  if(job!==lookup)return
  stopLookup()
  if(data.error)return say('promptNote',data.error)
  promptRows=promptRows.filter(r=>r.t!==t||r.title!==prompt)
  const hits=data.boxes.map((b,i)=>({id:'prompt-'+t+'-'+prompt+i,t,title:prompt,kind:'object',source:'Grounding DINO',
   x:(b.x+b.x2)/2,y:(b.y+b.y2)/2,box:b,scale:b.y2-b.y,verified:false}))
  promptRows.push(...hits)
  say('promptNote',hits.length+' possible matches at '+t.toFixed(1)+'s. Check the Objects tab.')
  dirty=true;report()
  if(hits.length&&!scanning)studio.queryObject(hits[0])
 }
 job.onerror=()=>{if(lookup===job){stopLookup();say('promptNote','Search failed. Check available memory.')}}
 job.postMessage({init:true,search:true,files:{dino:file},prompt,pixels},[pixels.buffer])
}

}
