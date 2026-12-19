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

// Both new models are comparison-only. Their inputs are three independent
// VideoMAE means for the same proposal. No Qwen response enters this function.
function compareActions(report,raw){
 const {pairs,comparison:m}=report
 if(m.labels.length!==9||m.motion.length!==pairs.candidates.length||
  raw.length!==2304+2304*9+9+2*(64*2304+64+9*64+9)+2304*m.motion.length)throw Error('Invalid pair pack')
 let at=0
 function take(n){at+=n;return raw.subarray(at-n,at)}
 function layer(n,d){
  const weights=take(n*d),bias=take(n)
  return x=>{
   const out=Float64Array.from(bias)
   for(let i=0;i<n;i++)for(let j=0;j<d;j++)out[i]+=weights[i*d+j]*x[j]
   return out
  }
 }
 const center=take(2304),linear=layer(9,2304)
 const nets=[0,1].map(()=>[layer(64,2304),layer(9,64)])
 function decide(scores,threshold,motion){
  const order=Array.from(scores.keys()).sort((a,b)=>scores[b]-scores[a])
  const best=order[0],margin=scores[best]-scores[order[1]]
  return {label:motion?m.labels[best]:'unknown',motion,threshold,margin,verified:false,
   review:motion&&best!==8&&margin>=threshold}
 }
 pairs.candidates.forEach((r,index)=>{
  const x=Float64Array.from(take(2304),(v,j)=>v-center[j])
  for(let i=0;i<2304;i+=768){
   const norm=Math.sqrt(3)*Math.max(1e-6,Math.hypot(...x.subarray(i,i+768)))
   for(let j=i;j<i+768;j++)x[j]/=norm
  }
  r.interaction=decide(linear(x),m.ridge,m.motion[index])
  const output=new Float64Array(9)
  for(const [hidden,out] of nets){
   const scores=out(hidden(x.map(t=>t*12)).map(gelu))
   for(let i=0;i<9;i++)output[i]+=scores[i]/2
  }
  r.neural=decide(output,m.cut,m.motion[index])
 })
 pairs.interaction_status='comparison only'
}
async function verifiedPack(file,digest){
 const raw=await (await fetch('ensemble/'+file)).arrayBuffer()
 const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',raw))
 if(Array.from(hash,x=>x.toString(16).padStart(2,'0')).join('')!==digest)throw Error('Invalid pack')
 return new Float32Array(raw)
}
if(typeof module!=='undefined')module.exports={inferPack,peaks,compareActions}
else self.onmessage=async({data:sha})=>{
 try{
  const meta=await (await fetch('ensemble/sample.json')).json()
  if(meta.video_sha256!==sha)throw Error('Different video')
  const report=inferPack(meta,await verifiedPack('sample.bin',meta.sha256))
  if(meta.comparison){
   try{compareActions(report,await verifiedPack('interaction.bin',meta.comparison.sha))}
   catch{report.pairs.interaction_status='comparison unavailable'}
  }
  self.postMessage(report)
 }catch{self.postMessage(null)}
}
