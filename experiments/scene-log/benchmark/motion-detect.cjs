const fs=require('fs'),vm=require('vm')
const ctx={Uint8Array,Float32Array,ArrayBuffer,console,location:{href:'https://example.com/'},Buffer,WebAssembly,TextEncoder,TextDecoder,setTimeout,clearTimeout,performance,URL,Blob,fetch:async()=>new Response(fs.readFileSync('ort-wasm.wasm'),{headers:{'Content-Type':'application/wasm'}}),Response,__dirname:process.cwd()}
vm.createContext(ctx)
vm.runInContext(fs.readFileSync('ort.wasm.min.js','utf8'),ctx)
const ort=ctx.ort
ctx.importScripts=()=>{}
ctx.self=ctx;ctx.location.href='https://example.org/detect.js'
ctx.fetch=async url=>new Response(fs.readFileSync(String(url).endsWith('.onnx')?'nano.onnx':'ort-wasm.wasm'),{headers:{'Content-Type':'application/wasm'}})
ctx.postMessage=m=>{if(m.error)throw Error(m.error);if(!m.ready)results.push({t:m.t,boxes:process.argv.includes("--support")?m.boxes.concat(m.support||[]):m.boxes})}
const results=[]
vm.runInContext(fs.readFileSync('detect.js','utf8'),ctx)
;(async()=>{
await ctx.onmessage({data:{init:true}})
const size=416*416*4
const name=process.argv[2]
if(!name)throw Error("Supply a clip path for the output prefix")
const raw=fs.readFileSync(0)
const n=raw.length/size
if(!Number.isInteger(n)||!n)throw Error("Expected complete RGBA frames")
for(let i=0;i<n;i++)await ctx.onmessage({data:{t:.25+i*.5,w:416,h:312,pixels:raw.subarray(i*size,(i+1)*size)}})
fs.writeFileSync(name+'.json',JSON.stringify(results))
console.log(n,Math.max(...results.map(s=>s.boxes.filter(b=>b.label==='person').length)))
})()
