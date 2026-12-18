import * as ort from './ort.webgpu.bundle.min.mjs'
import {runtime,session,verified,yolo,ground,pose} from './vision.mjs'
const nets={}
let backend,detector,vocab
async function create(kind,file,gpu){
 const bytes=await verified(kind,new Uint8Array(await file.arrayBuffer()))
 const loaded=await session(bytes,gpu)
 nets[kind]=loaded.net
 return loaded.backend
}
async function init({files={},cpu=false,search=false}){
 const wasm=await fetch('ort-wasm-simd-threaded.jsep.wasm')
 if(!wasm.ok)throw Error('Runtime unavailable')
 runtime(new Uint8Array(await wasm.arrayBuffer()))
 if(search){
  vocab=new Map((await (await fetch('bert-vocab.txt')).text()).split(/\r?\n/).map((w,i)=>[w,i]))
  backend=await create('dino',files.dino,false)
  return
 }
 detector=files.yolo?'yolo':'nano'
 if(detector==='nano'){
  globalThis.ort=ort
  globalThis.moduleDetector=true
  await import('./detect.js')
 }
 backend=await create(detector,files.yolo||await fetch('nano.onnx'),!cpu)
 if(files.pose)await create('pose',files.pose,!cpu)
 postMessage({ready:true,detector,backend,pose:!!files.pose})
}
async function keypoints(bitmap,boxes){
 const canvas=new OffscreenCanvas(192,256),ctx=canvas.getContext('2d',{willReadFrequently:true})
 const w=bitmap.width,h=bitmap.height
 for(const box of boxes.filter(b=>b.label==='person'&&b.score>=.45).slice(0,12)){
  const height=1.25*Math.max((box.y2-box.y)*h,(box.x2-box.x)*w*4/3)
  const width=.75*height,x=(box.x+box.x2)*w/2-width/2,y=(box.y+box.y2)*h/2-height/2
  ctx.clearRect(0,0,192,256)
  ctx.drawImage(bitmap,x,y,width,height,0,0,192,256)
  const points=await pose(nets.pose,ctx.getImageData(0,0,192,256).data)
  box.pose=points.map(([u,v,p])=>[(x+u*width)/w,(y+v*height)/h,p])
 }
}
self.onmessage=async({data})=>{
 try{
  if(data.init)await init(data)
  if(data.search){
   const boxes=await ground(nets.dino,data.pixels,data.prompt,vocab)
   postMessage({boxes})
  }else if(!data.init){
   const all=detector==='yolo'?await yolo(nets.yolo,data):await globalThis.nanoInfer(data,nets.nano)
   if(nets.pose)await keypoints(data.bitmap,all)
   postMessage({id:data.id,t:data.t,boxes:all.filter(b=>b.score>=.45),support:all.filter(b=>b.score<.45)})
  }
 }catch(e){postMessage({error:e.message||String(e),backend})}
 finally{data.bitmap?.close()}
}
