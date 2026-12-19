const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs')
const read=file=>fs.readFileSync(__dirname+'/'+file,'utf8')
function createElement(){
 return {children:[],setAttribute(k,v){this[k]=v},append(...els){this.children.push(...els)},replaceChildren(...els){this.children=els}}
}
const doc=Object.fromEntries([...read('lab.html').matchAll(/\bid=(\w+)/g)].map(m=>[m[1],createElement()]))
const data=JSON.parse(read('lab-data.json'))
Object.assign(doc.movie,{readyState:1,pause(){},duration:20})
vm.runInNewContext(read('lab.js')+'\nshowLab(data)',{data,document:{getElementById:k=>doc[k],createElement},fetch:()=>new Promise(()=>{})})
assert.equal(doc.found.textContent,'58 / 86')
assert.equal(doc.rail.children.length,21)
assert.equal(doc.movie.currentTime,17.3)
assert.equal(doc.votes.children.length,6)
doc.prev.onclick()
assert.equal(doc.movie.currentTime,17.2)
doc.first.onclick()
assert.equal(doc.movie.currentTime,4)
doc.ucf.onclick()
assert.match(doc.partition.textContent,/3769/)
assert.equal(doc.chart.children.length,6)
assert.equal(doc.pairTable.children[0].children.length,2)
global.SceneContext=require('./context')
const related=require('./similar')
function sets(label){
 return Array.from({length:22},(_,i)=>({t:i/2,boxes:[{x:.01+i*.03,y:.4,x2:.09+i*.03,y2:.6,label,trackId:1}]}))
}
for(const label of ['person','truck']){
 const e={kind:label==='person'?'return':'object',t:1.5,x:.14,y:.5}
 const frames=sets(label)
 const matches=related(frames,e)
 assert(matches.length>0 && matches.every(m=>m.t>=4.5))
 frames[3].cut=true
 assert.deepEqual(related(frames,e),[])
}
console.log('Playback comparison, audit metrics, people, objects and track discontinuities passed.')
const temporal=require('./temporal-report')
const sha='a'.repeat(64),proposal={t:3.25,score:.7,label:'push',verified:false}
const report={video_sha256:sha,duration:12,schema:'temporal-scan-v1',alerts:[proposal]}
assert.equal(temporal(report,sha,12)[0].title,'Possible push')
assert.throws(()=>temporal(report,'b'.repeat(64),12))
for(const patch of [{verified:true},{t:14},{label:'unknown'},{score:NaN}])
 assert.throws(()=>temporal({...report,alerts:[{...proposal,...patch}]},sha,12))
assert.throws(()=>temporal({...report,alerts:[proposal,proposal]},sha,12))
