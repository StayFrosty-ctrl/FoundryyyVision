function temporalEvents(report,sha,duration){
 if(report?.schema!=='temporal-scan-v1'||!/^[a-f0-9]{64}$/.test(sha)||report.video_sha256!==sha||
 !Number.isFinite(duration)||!Number.isFinite(report.duration)||duration<=0||Math.abs(duration-report.duration)>.25||
 !Array.isArray(report.alerts)||report.alerts.length>Math.min(10000,Math.ceil(duration/3)))throw Error('Invalid scan')
 let last=-Infinity
 return report.alerts.map(({t,label,score,verified})=>{
  if(!Number.isFinite(t)||t<0||t>duration||t-last<3||verified!==false||!Number.isFinite(score)||score<0||score>1||
   !['handshake','hug','kick','point','punch','push'].includes(label))throw Error('Invalid candidate')
  last=t
  return {id:'temporal-'+t,t,kind:'temporal',title:'Possible '+label,label,context:true,verified:false,score,
   reason:'Experimental scan · review the whole frame'}
 })
}
if(typeof module!=='undefined')module.exports=temporalEvents
