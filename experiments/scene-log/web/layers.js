// Render the same media clock for the samples, events, watch rules and player.
function activityRibbon(canvas,samples,duration,events) {
 if(!Number.isFinite(duration)||!duration)return
 const width=canvas.width=960,height=canvas.height=104
 const ctx=canvas.getContext('2d')
 ctx.fillStyle='#101417';ctx.fillRect(0,0,width,height)
 ctx.fillStyle='#263036'
 for(let x=0;x<width;x+=60)ctx.fillRect(x,0,1,height)
 for(const y of [36,72])ctx.fillRect(0,y,width,1)
 const bins=new Uint8Array(160*2)
 for(const s of samples.values()){
  const i=Math.max(0,Math.min(159,Math.floor(160*s.t/duration)))
  const people=s.boxes.filter(b=>b.label==='person').length
  const cars=s.boxes.filter(b=>['bus','motorcycle','truck','car'].includes(b.label)).length
  bins[i]=Math.max(bins[i],people)
  bins[i+160]=Math.max(bins[i+160],cars)
  ctx.fillStyle='#40494b';ctx.fillRect(i*6,101,5,3)
 }
 for(let i=0;i<320;i++){
  if(!bins[i])continue
  ctx.fillStyle=i<160?'#b6ee74':'#71d7fd'
  const h=Math.min(30,4+bins[i]*3)
  ctx.fillRect(i%160*6,(i<160?34:70)-h,4.8,h)
 }
 for(const e of events){
  if(!e.alert&&!e.cut)continue
  ctx.fillStyle=e.alert?'#ffc87d':'#ffac62'
  ctx.fillRect(width*e.start/duration,e.alert?78:90,Math.max(4,width*(e.end-e.start)/duration),9)
 }
}
