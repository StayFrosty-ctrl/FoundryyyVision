// Separate predictions from target matching. Only raw boxes and cuts go into detection.
const fs=require('node:fs'),path=require('node:path')
const tcn=require('../web/temporal')
const {sceneSummary}=require('../web/summary')
const read=file=>JSON.parse(fs.readFileSync(file))
const [weights,campus,dir]=process.argv.slice(2)
const model=read(weights)
for(const split of ['campus','external']){
 const files=split==='campus'?[campus]:fs.readdirSync(dir).filter(n=>n.endsWith('.mp4.json')).sort().map(n=>path.join(dir,n))
 const groups={}
 for(const file of files){
  const id=split==='campus'?split:path.basename(file).split('.')[0]
  const frames=read(file).map(({t,boxes,cut})=>({t,boxes,cut}))
  const neural=tcn.detect(process.argv.includes('--associate')?require('../web/association')(frames):frames,model)
  const rules=sceneSummary(frames).encounters.filter(e=>e.kind)
  groups[id]={neural,rules,combined:tcn.merge(rules,neural)}
 }
 const probes=split==='campus'?require('./campus.json'):require('../benchmark/motion-probes.json')
 console.log(split,files.length,'clips')
 for(const key of ['rules','neural','combined']){
  const used=new Set()
  const matches=probes.map(([id,kind,t,x,y])=>{
   const event=groups[id][key].find(e=>!used.has(e)&&e.kind===kind&&Math.abs((e.t??e.start)-t)<=1.5&&Math.hypot(e.x-x,e.y-y)<=.18)
   if(event)used.add(event)
   return event?(event.t??event.start):'-'
  })
  console.log(key,'probes',matches,'total flags',Object.values(groups).reduce((n,g)=>n+g[key].length,0))
 }
 if(split==='campus')console.log(groups.campus.neural.map(e=>[e.kind,e.t,+e.x.toFixed(2),+e.y.toFixed(2)]))
}
