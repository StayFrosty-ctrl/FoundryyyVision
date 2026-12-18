const tcn=require('../web/temporal')
const model=require('./reviewed.json')
const fs=require('node:fs')
for(const [id,kind,t,x,y] of require('../benchmark/motion-probes.json')){
 const frames=JSON.parse(fs.readFileSync(process.argv[2]+'/'+id+'.mp4.json'))
 const near=p=>Math.hypot(p.x-x,p.y-y)<=.18
 const counts=frames.filter(f=>Math.abs(f.t-t)<1.5).map(f=>f.boxes.filter(b=>b.label==='person'&&near({x:(b.x+b.x2)/2,y:(b.y+b.y2)/2})).length)
 const scores=[...tcn.windows(frames)].filter(p=>near(p)&&Math.abs(p.t-t)<=1.5).map(w=>tcn.scores(w.input,model)[model.classes.indexOf(kind)])
 console.log(id,kind,counts.join(','),scores.length,scores.length?Math.max(...scores).toFixed(4):'no track',model.thresholds[model.classes.indexOf(kind)])
}
