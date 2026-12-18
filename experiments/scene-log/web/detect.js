if(!self.moduleDetector){
importScripts('ort.wasm.min.js')
ort.env.wasm.simd=false
ort.env.wasm.numThreads=1
ort.env.wasm.wasmPaths=new URL('.',self.location.href).href
ort.env.logLevel='error'
}
const labels={0:'person',1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck',16:'dog',24:'backpack',26:'handbag',28:'suitcase'}
const size=416*416
function overlap(a,b){
 const area=r=>(r.x2-r.x)*(r.y2-r.y)
 const i=Math.max(0,Math.min(a.x2,b.x2)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y,b.y))
 return i/(area(a)+area(b)-i)
}
async function infer({pixels,w,h},modelOverride=model){
 const data=new Float32Array(3*size)
 for(let i=0;i<size;i++){
  data[i]=(pixels[i*4+2]-103.53)/57.375
  data[i+size]=(pixels[i*4+1]-116.28)/57.12
  data[i+2*size]=(pixels[i*4]-123.675)/58.395
 }
 const out=Object.values(await modelOverride.run({[modelOverride.inputNames[0]]:new ort.Tensor('float32',data,[1,3,416,416])}))
 const candidates=[]
 const clip=n=>Math.max(0,Math.min(1,n))
 for(const scores of out.filter(s=>s.dims[2]===80)){
  const count=scores.dims[1],cols=Math.sqrt(count),stride=416/cols
  const distances=out.find(d=>d.dims[2]===32&&d.dims[1]===count).data
  for(let i=0;i<count;i++){
   let k=0
   for(let j=1;j<80;j++)if(scores.data[80*i+j]>scores.data[80*i+k])k=j
   const score=scores.data[80*i+k],label=labels[k]
   if(!label||score<(label==="dog" ? .72:label==="person" ? .22:.45))continue
   const [l,t,r,b]=[0,1,2,3].map(d=>{
    let sum=0,val=0
    for(let j=0;j<8;j++){const p=Math.exp(distances[i*32+d*8+j]);sum+=p;val+=p*j}
    return stride*val/sum
   })
   const cx=(i%cols+.5)*stride-.5-(416-w)/2,cy=(Math.floor(i/cols)+.5)*stride-.5-(416-h)/2
   const box={label,score,x:clip((cx-l)/w),y:clip((cy-t)/h),x2:clip((cx+r)/w),y2:clip((cy+b)/h)}
   if(box.x2>box.x&&box.y2>box.y)candidates.push(box)
  }
 }
 const results=[]
 for(const d of candidates.sort((a,b)=>b.score-a.score)){
  if(!results.some(x=>overlap(x,d)>.5))results.push(d)
  if(results.length===40)break
 }
 return results
}
let model
if(self.moduleDetector)self.nanoInfer=infer
else self.onmessage=async ({data})=>{
 try{
  if(data.init){
   const res=await fetch('nano.onnx')
   if(!res.ok)throw Error('Model unavailable')
   model=await ort.InferenceSession.create(new Uint8Array(await res.arrayBuffer()),{executionProviders:['wasm'],logSeverityLevel:3})
   postMessage({ready:true})
  }else{
   const all=await infer(data)
   postMessage({id:data.id,t:data.t,boxes:all.filter(b=>b.score>=.45),support:all.filter(b=>b.score<.45)})
  }
 }catch(e){postMessage({error:String(e)})}
}
