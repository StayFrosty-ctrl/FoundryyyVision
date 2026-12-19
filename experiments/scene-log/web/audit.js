// Raw outputs are unverified. Build only one page of rows at a time.
function* auditHits(report,filter){
 const ok=(t,x,y,scale)=>[t,x,y,scale].every(Number.isFinite)&&t>=0&&t<=report.duration&&x>=0&&x<=1&&y>=0&&y<=1&&scale>0&&scale<=1
 for(const r of report.candidates){
  const {t,x,y,scale}=r
  if(!ok(t,x,y,scale)||typeof r.answer!=='string'||r.answer.length>48)continue
  const primary=r.answer.replaceAll('_',' ')
  const title=r.review_contact?'Conflicting contact · primary '+primary:'Pair · '+primary
  const votes=r.checks||r.secondary
  const status=['agree','disagree','abstain'].includes(r.shadow?.status)?' · Probe '+r.shadow.status:''
  const temporal=actionEvidence(r)
  const probes=r.pair_heads
  const votesByModel=probes?['pair','alt-pair','joint'].map(key=>actionEvidence({temporal_action:probes[key]})):[]
  const compare=votesByModel.length&&votesByModel.every(Boolean)?' · Temporal · VideoMAE '+votesByModel[0]+' · V-JEPA 2 '+votesByModel[1]+' · Joint '+votesByModel[2]:''
  const detail=(Array.isArray(votes)?votes.filter(v=>v==='A').length+'/3 handshake votes':'Primary view')+status+(compare||(temporal?' · Temporal '+temporal:''))
  if((title+' '+detail).toLowerCase().includes(filter))yield {t,x,y,scale,title,detail}
 }
 for(const e of gestureEvents(report,report.duration)){
  const detail='Pose · P'+String(e.trackId).padStart(2,'0')
  if((e.title+' '+detail).toLowerCase().includes(filter))yield {...e,detail}
 }
 if(Array.isArray(report.walking_estimates))for(const r of report.walking_estimates){
  if(!r||!['walking','little displacement'].includes(r.kind)||!Number.isSafeInteger(r.trackId)||
     r.trackId<0||!Array.isArray(r.box)||r.box.length!==4||!r.box.every(Number.isFinite))continue
  const [x,y,x2,y2]=r.box,t=r.t
  if(!ok(t,x,y,y2-y)||x2<=x||x2>1||y2>1)continue
  const title='P'+String(r.trackId).padStart(2,'0')+' · '+r.kind
  if(title.toLowerCase().includes(filter))yield {t,x:(x+x2)/2,y:(y+y2)/2,scale:y2-y,box:{x,y,x2,y2},title,detail:'Motion estimate'}
 }
 if(!Array.isArray(report.detections))return
 for(const row of report.detections){
  if(!Array.isArray(row)||!Array.isArray(row[1]))continue
  const t=row[0]
  for(const tag of row[1]){
   if(!Array.isArray(tag))continue
   const [name,x,y,x2,y2,score]=tag
   if(typeof name!=='string'||name.length>40||!name.toLowerCase().includes(filter)||
      !ok(t,x,y,y2-y)||![x2,y2,score].every(Number.isFinite)||x2<=x||x2>1||y2>1||score<0||score>1)continue
   yield {t,x:(x+x2)/2,y:(y+y2)/2,scale:y2-y,box:{x,y,x2,y2},title:name,detail:'YOLO · '+Math.round(score*100)+'%'}
  }
 }
}
function auditPanel(){
 let source,offset=0
 const panel=$('auditPanel'),list=$('auditRows'),filter=$('auditFilter')
 function show(){
  list.replaceChildren()
  if(!source||!panel.open)return
  let count=0
  const page=20
  for(const row of auditHits(source,filter.value.trim().toLowerCase())){
   count++
   if(count<=offset)continue
   if(count>offset+page)break
   const b=document.createElement('button')
   for(const value of [row.t.toFixed(1)+'s',row.title,row.detail]){
    const span=document.createElement('span')
    span.textContent=value;b.append(span)
   }
   b.onclick=()=>studio.audit({...row,id:'raw-'+row.t,kind:'raw',title:row.title+' · unverified'})
   list.append(b)
  }
  $('auditBefore').disabled=offset===0
  $('auditNext').disabled=count<=offset+page
  $('auditPage').textContent=count?offset+1+'–'+Math.min(count,offset+page):'No matches'
 }
 filter.oninput=()=>{offset=0;show()}
 $('auditBefore').onclick=()=>{offset=Math.max(0,offset-20);show()}
 $('auditNext').onclick=()=>{offset+=20;show()}
 panel.ontoggle=show
 return report=>{
  panel.hidden=!report
  if(report!==source){source=report;filter.value='';offset=0;show()}
 }
}
