// The GPU encodes each view through Pool.trunk[3]. Run the rest of each trained
// head here, without blocking playback. The binary contains no event labels.
function softmax(values){
 const high=Math.max(...values),exps=values.map(v=>Math.exp(v-high))
 const sum=exps.reduce((a,b)=>a+b,0)
 return exps.map(v=>v/sum)
}
function gelu(x){
 // Abramowitz and Stegun 7.1.26 for erf(x / sqrt(2)).
 const t=1/(1+.3275911*Math.abs(x)*Math.SQRT1_2)
 const erf=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-x*x/2)
 return x*.5*(1+Math.sign(x)*erf)
}
function classify(a,x){
 const v=new Float64Array(1024)
 for(let c=0;c<128;c++){
  const offset=c*8
  v.fill(a.bias[c],offset,offset+8)
  for(let i=0;i<128;i++){
   const k=(c*128+i)*3
   for(let t=0;t<8;t++){
    const n=8*i+t
    v[offset+t]+=(t?x[n-1]*a.conv[k]:0)+x[n]*a.conv[k+1]+(t<7?x[n+1]*a.conv[k+2]:0)
   }
  }
 }
 // GroupNorm over eight groups of 16 channels x eight instants.
 for(let g=0;g<1024;g+=128){
  let sum=0,ss=0
  for(let i=g;i<g+128;i++){sum+=v[i];ss+=v[i]*v[i]}
  const mean=sum/128,sd=Math.sqrt(Math.max(0,ss/128-mean*mean)+1e-5)
  for(let i=g;i<g+128;i++)v[i]=gelu((v[i]-mean)/sd*a.scale[i>>3]+a.shift[i>>3])
 }
 const logits=new Float64Array(8).fill(a.attBias[0])
 for(let i=0;i<1024;i++)logits[i%8]+=v[i]*a.att[i>>3]
 const weights=softmax(logits),pool=new Float64Array(384)
 pool.fill(-Infinity,128,256)
 for(let i=0;i<1024;i++){
  const c=i>>3,t=i%8
  pool[c]+=weights[t]*v[i]
  pool[128+c]=Math.max(pool[128+c],v[i])
  pool[256+c]+=v[i]*(t<4?-.25:.25)
 }
 const scores=Array.from(a.outBias)
 for(let i=0;i<7;i++)for(let j=0;j<384;j++)scores[i]+=pool[j]*a.linear[i*384+j]
 return softmax(scores)
}
function peaks(report){
 const {probabilities:p,config,labels}=report
 const ranked=p.map((row,j)=>{
  const scores=row.slice(0,6).map((x,i)=>(2*x+(p[j-1]||row)[i]+(p[j+1]||row)[i])/4)
  const score=Math.max(...scores)
  return {t:.25+.5*j,score,label:labels[scores.indexOf(score)],verified:false}
 }).sort((a,b)=>b.score-a.score)
 const alerts=[]
 for(const e of ranked){
  if(e.score<config.cut)break
  if(!alerts.some(r=>Math.abs(r.t-e.t)<config.spacing))alerts.push({...e,score:+e.score.toFixed(5)})
 }
 return alerts.sort((a,b)=>a.t-b.t)
}
function inferPack(meta,raw){
 if(meta.config.models.join()!=='1,3,5,7'||meta.config.independent||meta.windows<1||
    !Number.isInteger(meta.windows)||raw.length!==4*(128*384+128*4+1+384*7+7)+8192*meta.windows)throw Error('Wrong model pack')
 let offset=0
 function take(n){offset+=n;return raw.subarray(offset-n,offset)}
 const probabilities=Array.from({length:meta.windows},()=>Array(7).fill(0))
 for(const views of [1,3,1,3]){
  const a={conv:take(49152),bias:take(128),scale:take(128),shift:take(128),att:take(128),attBias:take(1),linear:take(2688),outBias:take(7)}
  for(const row of probabilities)for(let i=0;i<views;i++){
   const y=classify(a,take(1024))
   for(let j=0;j<7;j++)row[j]+=y[j]/(views*4)
  }
 }
 const report={...meta,probabilities}
 report.alerts=peaks(report)
 return report
}
if(typeof module!=='undefined')module.exports={inferPack,peaks}
else self.onmessage=async({data:sha})=>{
 try{
  const meta=await (await fetch('ensemble/sample.json')).json()
  if(meta.video_sha256!==sha)throw Error('Different video')
  const raw=await (await fetch('ensemble/sample.bin')).arrayBuffer()
  const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',raw))
  if(Array.from(hash,x=>x.toString(16).padStart(2,'0')).join('')!==meta.sha256)throw Error('Invalid pack')
  self.postMessage(inferPack(meta,new Float32Array(raw)))
 }catch{self.postMessage(null)}
}
