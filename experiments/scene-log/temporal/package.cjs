// Embed JSON for file:// and offline playback without a fetch dependency.
const fs=require('node:fs'),path=require('node:path')
const models={base:require('./base.json'),reviewed:require('./reviewed.json')}
for(const m of Object.values(models)){
 if(m.version!==1||m.classes.join()!=='return,approach,separation'||m.thresholds.length!==3||
    !m.thresholds.every(n=>n>0&&n<1))throw Error('Unsupported model')
 const [w,b,v,c]=m.params
 if(w.length!==12||b.length!==32||v.length!==96||c.length!==3||
    w.some(r=>r.length!==32)||v.some(r=>r.length!==3)||!m.params.flat(2).every(Number.isFinite))
  throw Error('Invalid model weights')
}
fs.writeFileSync(path.join(__dirname,'../web/motion-weights.js'),'const motionWeights='+JSON.stringify(models)+'\n')
