const fs=require('node:fs'),path=require('node:path'),associate=require('../web/association')
const {sizePeaks}=require('../web/recovery')
for(const dir of process.argv.slice(2)){
 let total=0
 for(const name of fs.readdirSync(dir).filter(n=>n.endsWith('.mp4.json'))){
  const frames=JSON.parse(fs.readFileSync(path.join(dir,name)))
  const peaks=sizePeaks(associate(frames.map(f=>({...f,boxes:f.boxes.filter(b=>b.score>=.45)}))))
  if(peaks.length)console.log(name,peaks.map(e=>e.t))
  total+=peaks.length
 }
 console.log(dir,total)
}
