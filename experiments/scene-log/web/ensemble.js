// Local scoring only uses a pack matching the bundled video. New footage requires
// an explicit upload to a private worker or a matching offline report.
let modelReport=null,modelTask=null,modelEpoch=0,uploadController=null
function cancelInference(){
 modelEpoch++
 modelTask?.terminate()
 modelTask=null
 uploadController?.abort()
 uploadController=null
 $('gpuSubmit').disabled=false
}
function clearEnsemble(){
 cancelInference()
 modelReport=null
 scanWindowCount=0
 showPairs([])
 $('gpuKey').value=''
 $('saveScan').hidden=$('scanSeek').hidden=true
 say('windowScore','')
 say('trackHealth','')
 say('gpuState','')
 say('modelSource','No scan')
 say('modelState','Connect a GPU or import a matching report. Browser tracking runs separately.')
}
function trackHealth(pairs){
 if(!pairs?.tracks?.length)return ''
 const times=new Map(),cadence=reportCadence(pairs)
 let longest=0
 for(const [t,rows] of pairs.tracks)for(const [id] of rows){
  if(times.has(id))longest=Math.max(longest,t-times.get(id)-cadence)
  times.set(id,t)
 }
 return times.size+' temporary track IDs · '+(longest>.01?'longest internal gap '+longest.toFixed(1)+'s':'no internal gaps recorded')+
  '. IDs may split or switch. Unique people unknown.'
}
function showPairs(rows){
 const table=$('pairTable')
 table.replaceChildren()
 $('pairComparison').hidden=!rows.length
 if(!rows.length)return
 say('probeCount','Compare pair models · '+rows.length+' windows')
 function add(cells,r){
  const line=document.createElement(r?'button':'div')
  for(const value of cells){
   const cell=document.createElement('span')
   cell.textContent=value
   line.append(cell)
  }
  if(r){
   line.dataset.conflict=String(!!r.review_contact)
   line.onclick=()=>studio.audit({kind:'raw',title:'Qwen · '+r.answer,detail:'Unverified pair window',
    t:r.t,x:r.x,y:r.y,scale:r.scale,id:'probe-'+r.t})
  }
  table.append(line)
 }
 function prediction(r){
  const allowed=['handshake','hug','kick','point','punch','push','high five','kiss']
  if(!r||r.verified!==false)return 'n/a'
  return r.review===true&&allowed.includes(r.label)?r.label:'—'
 }
 add(['Time','Qwen','VideoMAE','V-JEPA 2','Joint','Multi-view','Neural','Greeting'])
 for(const r of rows.slice(0,100)){
  if(![r.t,r.x,r.y,r.scale].every(Number.isFinite)||r.t<0||r.t>v.duration||r.x<0||r.x>1||
     r.y<0||r.y>1||r.scale<=0||r.scale>1||typeof r.answer!=='string'||r.answer.length>32)continue
  const probes=['pair','alt-pair','joint'].map(key=>{
   const s=actionEvidence({temporal_action:r.pair_heads?.[key]})
   return s==='abstain'?'—':s||'n/a'
  })
  const votes=r.checks||r.secondary
  add([r.t.toFixed(1)+'s',r.answer,...probes,prediction(r.interaction),prediction(r.neural),Array.isArray(votes)?votes.filter(x=>x==='A').length+'/3':'n/a'],r)
 }
 if(rows.length>100)say('probeCount','Compare pair models · first 100 of '+rows.length)
}
function showWindow(){
 const rows=modelReport?.probabilities
 if(!rows)return
 const j=Math.min(rows.length-1,Math.max(0,Math.floor(v.currentTime*2)))
 $('scanSeek').value=j
 const row=rows[j],best=Math.max(...row.slice(0,6))
 const label=modelReport.labels[row.indexOf(best)]
 say('windowScore',(.25+.5*j).toFixed(2)+'s · Raw score · '+label+' '+best.toFixed(3)+' · background '+row[6].toFixed(3))
}
function applyScan(parsed,sha,source){
 const events=temporalEvents(parsed,sha,v.duration)
 const rows=parsed.probabilities
 if(rows&&(!Array.isArray(rows)||!rows.length||rows.length!==parsed.windows||
    rows.length>Math.ceil(v.duration*2)+1||parsed.labels?.join()!=='handshake,hug,kick,point,punch,push,background'||
    !Number.isFinite(parsed.config?.cut)||rows.some(row=>!Array.isArray(row)||row.length!==7||
     row.some(n=>!Number.isFinite(n)||n<0||n>1)||Math.abs(row.reduce((a,b)=>a+b,0)-1)>.001)))throw Error('Invalid window data')
 if(parsed.pairs)applyPairs(parsed.pairs,sha)
 cancelInference()
 scanEvents=events
 modelReport=parsed
 showPairs(parsed.pairs?.candidates||[])
 say('trackHealth',trackHealth(parsed.pairs))
 scanWindowCount=rows?.length||0
 say('modelSource',source)
 say('modelState',(events.length?events.length+' action candidates':'No action alerts')+(rows?
  ' · '+rows.length+' windows · '+parsed.config.cut.toFixed(2)+' cutoff after smoothing. Pair and pose cues are scored separately.':''))
 $('saveScan').hidden=false
 $('scanSeek').hidden=!rows
 say('windowScore','')
 if(rows){
  $('scanSeek').max=rows.length-1
  const step=Math.max(1,Math.ceil(rows.length/600)),colors=[]
  for(let i=0;i<rows.length;i+=step){
   const strength=Math.max(...rows.slice(i,i+step).map(r=>Math.max(...r.slice(0,6))))
   colors.push('rgba(99,228,196,'+Math.min(1,.1+strength*2)+') '+100*i/rows.length+'% '+Math.min(100,100*(i+step)/rows.length)+'%')
  }
  $('scanSeek').style.background='linear-gradient(to right,'+colors.concat(colors.at(-1)).join(',')+')'
  showWindow()
 }
 dirty=true;report();paint()
}
async function scoreSample(){
 if(currentURL||localFile||typeof fetch==='undefined'||!Number.isFinite(v.duration)||modelReport||modelTask)return
 const ticket=++modelEpoch
 const unavailable=()=>{
  if(ticket!==modelEpoch)return
  cancelInference()
  say('modelSource','Scan unavailable')
  say('modelState','Could not verify the sample model pack. Use a connected GPU or import a scan.')
 }
 try{
  say('modelSource','Running four classifiers…')
  const sha=await videoHash(null)
  if(ticket!==modelEpoch)return
  const task=modelTask=new Worker('ensemble-worker.js')
  task.onerror=unavailable
  task.onmessage=({data})=>{
   if(ticket!==modelEpoch)return
   try{
    if(!data)throw Error()
    if(importedReport)delete data.pairs
    applyScan(data,sha,data.pairs?.interaction_status==='comparison unavailable'?'Extra classifiers unavailable · base scan only':'Live classifiers · saved GPU features and pair results')
   }catch{unavailable()}
  }
  task.postMessage(sha)
 }catch{unavailable()}
}
$('gpuSubmit').onclick=async()=>{
 const key=$('gpuKey').value.trim()
 if(!key)return say('gpuState','Enter the temporary key from your private GPU bridge.')
 if(!Number.isFinite(v.duration))return say('gpuState','Wait for the video to load.')
 cancelInference()
 const ticket=modelEpoch,ctrl=uploadController=new AbortController()
 $('gpuSubmit').disabled=true
 $('gpuKey').value=''
 say('gpuState','Checking video and connecting to your worker…')
 try{
  const url='http://127.0.0.1:8765/scan'
  const auth={Authorization:'Bearer '+key}
  const options={redirect:'error',credentials:'omit',signal:ctrl.signal}
  const check=await fetch(url,{...options,headers:auth,cache:'no-store'})
  if(!check.ok)throw Error(String(check.status))
  if(ticket!==modelEpoch)return
  const file=localFile||await (await fetch('sample.mp4')).blob()
  if(file.size>512*1024*1024)throw Error('size')
  const sha=await videoHash(file)
  if(ticket!==modelEpoch)return
  say('gpuState','Waiting for GPU results…')
  const res=await fetch(url,{...options,method:'POST',body:file,headers:{...auth,'Content-Type':'application/octet-stream'}})
  if(!res.ok)throw Error(String(res.status))
  const parsed=await res.json()
  if(ticket!==modelEpoch)return
  applyScan(parsed,sha,parsed.pairs?'GPU scan · actions + pairs':'GPU scan · actions')
  say('gpuState','Completed on '+parsed.gpu+'. Video hash verified.')
 }catch(e){
  if(ticket===modelEpoch)say('gpuState',e.message==='401'?'Invalid temporary key.':e.message==='size'?'Choose a video under 512 MB.':
   'Scan failed. Check the bridge, browser network permissions and input format. No new results applied.')
 }finally{
  if(ticket===modelEpoch){$('gpuSubmit').disabled=false;uploadController=null}
 }
}
$('saveScan').onclick=()=>{
 if(!modelReport)return
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(modelReport)],{type:'application/json'}))
 a.download='scan-'+modelReport.video_sha256.slice(0,12)+'.json'
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
$('scanSeek').oninput=()=>{v.currentTime=.25+Number($('scanSeek').value)*.5;showWindow()}
v.addEventListener('timeupdate',showWindow)
v.addEventListener('loadedmetadata',scoreSample)
clearEnsemble()
scoreSample()
