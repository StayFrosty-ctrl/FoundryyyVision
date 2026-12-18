import * as ort from './ort.webgpu.bundle.min.mjs'

export const hashes={
 yolo:'1d49fd53d95a9793ddb9712095e08bb74f9511d8be216d21bf89bc3f9643a365',
 pose:'a6c2f6a3896a4d51131d14d7a80a3d08b50f559af5a58a45d5b098aef510a70f',
 dino:'70bf2d3310d1ae73769c96a71e00cbf2861eb33a1f4d97d84a108a7bf02c03c9',
 nano:'4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186'
}
export async function verified(kind,bytes){
 const digest=await crypto.subtle.digest('SHA-256',bytes)
 if(Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('')!==hashes[kind])
  throw Error('Wrong '+kind+' model. See the exact file in Model setup.')
 return bytes
}
export function runtime(binary){
 ort.env.wasm.numThreads=globalThis.crossOriginIsolated?Math.min(4,navigator.hardwareConcurrency||1):1
 ort.env.wasm.wasmBinary=binary
 ort.env.logLevel='error'
}
export async function session(bytes,preferGPU=true){
 let gpu=false
 if(preferGPU&&globalThis.navigator?.gpu){
  try{gpu=!!await navigator.gpu.requestAdapter()}catch{}
 }
 for(const backend of gpu?['webgpu','wasm']:['wasm']){
  try{
   const net=await ort.InferenceSession.create(bytes,{executionProviders:[backend],logSeverityLevel:3})
   return {net,backend}
  }catch(err){if(backend==='wasm')throw err}
 }
}
const clamp=x=>Math.min(1,Math.max(0,x))
function overlap(a,b){
 const i=Math.max(0,Math.min(a.x2,b.x2)-Math.max(a.x,b.x))*Math.max(0,Math.min(a.y2,b.y2)-Math.max(a.y,b.y))
 return i/((a.x2-a.x)*(a.y2-a.y)+(b.x2-b.x)*(b.y2-b.y)-i)
}
function suppress(list){
 const out=[]
 for(const b of list.sort((a,b)=>b.score-a.score)){
  if(b.x2>b.x&&b.y2>b.y&&!out.some(a=>a.label===b.label&&overlap(a,b)>.5))out.push(b)
  if(out.length>=40)break
 }
 return out
}
const labels='person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush'.split(',')
function rgb(pixels,w,h,normalize){
 const size=w*h,a=new Float32Array(3*size)
 for(let c=0;c<3;c++){
  const mean=normalize?[.485,.456,.406][c]:0,std=normalize?[.229,.224,.225][c]:1
  for(let i=0;i<size;i++)a[i+c*size]=(pixels[i*4+c]/255-mean)/std
 }
 return new ort.Tensor('float32',a,[1,3,h,w])
}
export async function yolo(net,{pixels,w,h}){
 const result=await net.run({images:rgb(pixels,640,640,false)})
 const {data,dims}=result.output0
 const n=dims[2],candidates=[]
 for(let i=0;i<n;i++){
  let best=0,score=0
  for(let j=0;j<80;j++){
   const s=data[(4+j)*n+i]
   if(s>score){best=j;score=s}
  }
  if(score<(best===0?.15:.45))continue
  const x=data[i]-(640-w)/2,y=data[n+i]-(640-h)/2,dx=data[2*n+i]/2,dy=data[3*n+i]/2
  candidates.push({x:clamp((x-dx)/w),y:clamp((y-dy)/h),x2:clamp((x+dx)/w),y2:clamp((y+dy)/h),score,label:labels[best]})
 }
 return suppress(candidates)
}
function longs(values,shape=[1,values.length]){
 return new ort.Tensor('int64',BigInt64Array.from(values,BigInt),shape)
}
export function tokenize(prompt,vocab){
 const words=prompt.trim().toLowerCase().split(/\s+/),ids=[101]
 if(!/^[a-z0-9 ]{1,64}$/i.test(prompt)||!words[0])throw Error('Enter a short English object name.')
 for(const word of words){
  let start=0
  while(start<word.length){
   let end=word.length,token
   for(;end>start;end--){
    token=vocab.get((start?'##':'')+word.slice(start,end))
    if(token!==undefined)break
   }
   if(end===start)throw Error('Unrecognized word')
   ids.push(token);start=end
  }
 }
 return [...ids,1012,102]
}
export async function ground(net,pixels,prompt,vocab,threshold=.3){
 const ids=tokenize(prompt,vocab)
 const out=await net.run({pixel_values:rgb(pixels,800,800,true),input_ids:longs(ids),
  token_type_ids:longs(ids.map(()=>0)),attention_mask:longs(ids.map(()=>1)),
  pixel_mask:new ort.Tensor('int64',new BigInt64Array(640000).fill(1n),[1,800,800])})
 const boxes=[]
 for(let i=0;i<out.logits.dims[1];i++){
  let logit=-Infinity
  for(let j=1;j<ids.length-2;j++)logit=Math.max(logit,out.logits.data[256*i+j])
  const score=1/(1+Math.exp(-logit))
  if(!(score>=threshold))continue
  const [x,y,w,h]=out.pred_boxes.data.subarray(i*4,i*4+4)
  boxes.push({x:clamp(x-w/2),y:clamp(y-h/2),x2:clamp(x+w/2),y2:clamp(y+h/2),score,label:prompt})
 }
 return suppress(boxes)
}
export async function pose(net,pixels){
 const [sx,sy]=Object.values(await net.run({[net.inputNames[0]]:rgb(pixels,192,256,true)}))
 function peak(a,j){
  const width=a.dims[2],row=a.data.subarray(j*width,(j+1)*width)
  let k=0
  for(let i=1;i<width;i++)if(row[i]>row[k])k=i
  return [k/width,row[k]]
 }
 return Array.from({length:17},(_,j)=>{
  const [x,u]=peak(sx,j),[y,v]=peak(sy,j)
  return [x,y,Math.min(u,v)]
 })
}
