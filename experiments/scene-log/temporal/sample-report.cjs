// Raw cached detections only. No known moments or reviewed captions.
const fs=require('node:fs'),path=require('node:path')
const frames=JSON.parse(fs.readFileSync(path.join(__dirname,'../web/sample-frames.js'),'utf8').split('const sampleFrames=')[1].trim().replace(/;$/,''))
const tcn=require('../web/temporal')
const neural=tcn.detect(require('../web/association')(frames),require('./reviewed.json'))
const candidates=tcn.merge(require('../web/summary').sceneSummary(frames).encounters,neural)
console.log(JSON.stringify({findings:{candidates,neural}}))
