// Only proposals are imported. A report cannot create a confirmed review.
function pairEvents(report,hash,duration){
 if(!Number.isFinite(duration)||!Number.isFinite(report.duration)||Math.abs(report.duration-duration)>.3||
    report.video_sha256!==hash||report.schema!=='pair-review-v1'||
    !Array.isArray(report.candidates)||report.candidates.length>10000)throw Error('Report mismatch')
 const windows=report.candidates.filter(r=>r.answer==='handshake'||r.review_contact===true).map(({t,x,y,scale,pair,checks,answer,secondary,gap},index)=>{
  const conflict=answer!=='handshake'
  if(conflict&&(!Array.isArray(secondary)||secondary.length!==3||!secondary.every(v=>v==='A')))throw Error('Missing secondary evidence')
  if(![t,x,y,scale].every(Number.isFinite)||t<0||t>duration||x<0||x>1||y<0||y>1||scale<=0||scale>1)throw Error('Bad candidate')
  if(pair!==undefined&&(!Array.isArray(pair)||pair.length!==2||pair[0]===pair[1]||
    !pair.every(id=>Number.isSafeInteger(id)&&id>=0)))throw Error('Invalid pair')
  if(checks!==undefined&&(!Array.isArray(checks)||checks.length!==3||
    !checks.every(v=>['A','B','C','D','?'].includes(v))))throw Error('Invalid cross-check')
  const votes=checks?.filter(v=>v==='A').length
  return {t,pair,votes,conflict,primary:answer,gap:Number.isFinite(gap)&&gap>=0?gap:1,start:Math.max(0,t-1.5),end:Math.min(t+1.5,duration),x,y,scale,
   id:'gpu-'+index+'-'+t,kind:'handshake',title:conflict&&gap<=.12?'Possible handshake · check':conflict||votes<2?'Unclear contact':'Possible handshake',source:'Pair review',verified:false}
 })
 // Group overlapping views, but retain all input rows in the evidence file.
 const groups=[]
 for(const e of windows.sort((a,b)=>Number(a.conflict)-Number(b.conflict)||(b.votes??0)-(a.votes??0)||a.gap-b.gap)){
  const first=groups.find(r=>r.pair&&e.pair&&r.pair.some(i=>e.pair.includes(i))&&
    Math.abs(e.t-r.t)<1.5&&Math.hypot(e.x-r.x,e.y-r.y)<.6*Math.min(e.scale,r.scale))
  if(first)first.windows.push(e.t)
  else groups.push({...e,windows:[e.t]})
 }
 return groups.sort((a,b)=>a.t-b.t)
}
if(typeof module!=='undefined')module.exports=pairEvents

function importTracks(report,duration){
 const tracks=report.tracks??[]
 if(!Array.isArray(tracks)||tracks.length>200000)throw Error('Too many samples')
 let last=-1
 return tracks.map(([t,rows])=>{
  if(!Number.isFinite(t)||t<0||t<=last||t>duration+.1||!Array.isArray(rows)||rows.length>16)throw Error('Invalid sample')
  last=t
  const boxes=rows.map(([trackId,x,y,x2,y2,score])=>{
   if(!Number.isSafeInteger(trackId)||trackId<0||![x,y,x2,y2,score].every(n=>Number.isFinite(n)&&n>=0&&n<=1)||x2<=x||y2<=y)throw Error('Invalid box')
   return {label:'person',trackId,x,y,x2,y2,score,weak:score<.45}
  })
  return {t,boxes}
 })
}

function transferEvents(report,duration){
 const rows=report.transfers??[]
 if(!Array.isArray(rows)||rows.length>10000)throw Error('Invalid transfer candidates')
 return rows.map(({label,t,x,y,scale,start,end},index)=>{
  if(typeof label!=='string'||!/^[a-z ]{1,32}$/.test(label)||
     ![t,x,y,start,end,scale].every(Number.isFinite)||start<0||start>t||end<t||end>duration+.1||
     x<0||x>1||y<0||y>1||scale<=0||scale>1)throw Error('Bad transfer candidate')
  return {id:'holder-'+index+'-'+t,kind:'transferReview',label,t,x,y,scale,start,end,
          title:'Check holder · '+label,source:'Pair review',verified:false}
 })
}

function gestureEvents(report,duration){
 const rows=report.gestures??[]
 if(!Array.isArray(rows)||rows.length>10000)throw Error('Invalid gesture list')
 return rows.map(({kind,t,start,end,x,y,scale,trackId,peaks,salient})=>{
  if(kind!=='armsOpen'||!Number.isSafeInteger(trackId)||trackId<0||typeof salient!=='boolean'||
    ![t,start,end,x,y,scale].every(Number.isFinite)||start<0||start>t||t>end||end>duration+.1||
    x<0||x>1||y<0||y>1||scale<=0||scale>1||!Array.isArray(peaks)||peaks[0]!==t||
    !peaks.every((p,i)=>Number.isFinite(p)&&p>=start&&p<=end&&(!i||p>peaks[i-1])))throw Error('Bad gesture')
  return {id:'gesture-'+trackId+'-'+t,kind,t,start,end,x,y,scale,trackId,peaks,salient,
   title:peaks.length>1?'Repeated arm spread':'Arms spread',source:'Pose',verified:false}
 })
}

function reportCadence(report){
 const step=report.cadence??.25
 if(!Number.isFinite(step)||step<.03||step>1)throw Error('Invalid track interval')
 return step
}
