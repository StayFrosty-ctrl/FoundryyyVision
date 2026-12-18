const fs=require('node:fs'),path=require('node:path')
const associate=require('../web/association'),recover=require('../web/recovery')
const tcn=require('../web/temporal'),model=require('./reviewed.json')
const probes=process.argv.includes('--later')?require('./later.json'):require('../benchmark/motion-probes.json')
const totals=[0,0,0,0],matches=[0,0,0,0]
const dir=process.argv[2]
const files=fs.readdirSync(dir).filter(x=>x.endsWith('.mp4.json'))
for(const name of files){
 const all=JSON.parse(fs.readFileSync(path.join(dir,name)))
 const split=all.map(f=>({...f,boxes:f.boxes.filter(b=>b.score>=.45),support:f.boxes.filter(b=>b.score<.45)}))
 const results=[split,all,recover(split)].map(arr=>tcn.detect(associate(arr),model))
 results.push(results[0].concat(recover.extraMotion(split,results[0],associate,tcn,model)))
 results.forEach((hits,i)=>totals[i]+=hits.length)
 for(const [id,kind,t,x,y] of probes.filter(p=>p[0]===name.slice(0,3))){
  console.log(id,kind,results.map((hits,i)=>{
   const hit=hits.find(e=>e.kind===kind&&Math.abs(e.t-t)<=1.5&&Math.hypot(e.x-x,e.y-y)<=.18)
   if(hit)matches[i]++
   return hit?.t??'-'
  }))
 }
}
console.log(files.length,'clips. Strong only, all boxes, gap recovery, selective recovery',totals,matches)
