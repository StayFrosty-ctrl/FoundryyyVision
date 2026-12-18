// Exercise the production scripts with a lightweight media and DOM adapter.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const read=file=>fs.readFileSync(__dirname+'/'+file,'utf8')
const html=read('live.html'),doc={}
function el(){
 const classes=new Set()
 return {children:[],dataset:{},value:'',style:{setProperty(){}},setAttribute(k,v){this[k]=v},
 classList:{toggle(k,v){v??=!classes.has(k);if(v)classes.add(k);else classes.delete(k);return v},add(k){classes.add(k)},contains:k=>classes.has(k)},
 append(...items){this.children.push(...items)},replaceChildren(){this.children=[]},addEventListener(){},
 getBoundingClientRect(){return {left:0,top:0,width:384,height:288}},scrollIntoView(){},click(){this.onclick()},
 pause(){},getContext(){return {fillRect(){},drawImage(){}}},querySelector(){return el()}}
}
for(const [,id] of html.matchAll(/\bid=["']?(\w+)/g)){
 assert.ok(!doc[id],id)
 doc[id]=el()
}
doc.tabs.children=['All','Objects','Movement','Marked'].map(tab=>({...el(),dataset:{tab}}))
Object.assign(doc.v,{videoWidth:768,videoHeight:576,clientWidth:384,clientHeight:288,readyState:4,duration:20,currentTime:0})
Object.assign(doc.layer,{clientWidth:384,clientHeight:288})
const c=vm.createContext({window:{innerHeight:800},document:{body:el(),getElementById:id=>doc[id],createElement:el,addEventListener(){}},
 Worker:class{postMessage(){}},location:{hash:''},ResizeObserver:class{observe(){}},setInterval(){},setTimeout,clearTimeout,performance})
for(const [,file] of html.matchAll(/<script src="([^"]+)"/g))vm.runInContext(read(file),c,{filename:file})
const run=code=>vm.runInContext(code,c)
assert.equal(doc.v.currentTime,0)
assert.equal(doc.layer.children.length,0)
doc.v.paused=true;doc.moments.children.find(b=>b.children[1].children[0].textContent==="Handshake").click()
assert.equal(doc.v.currentTime,4)
assert.equal(doc.layer.children.at(-1).className,'spot')
doc.tabs.children[1].click()
assert.equal(doc.moments.children.length,2)
doc.moments.children[0].click()
assert.equal(doc.v.currentTime,3.25)
assert.match(doc.selection.textContent,/Narrow white/)
doc.zoomBtn.click()
assert.equal(doc.v.style.transform,'scale(2)')
doc.expand.click()
assert.equal(doc.expand['aria-pressed'],true)
for(const kind of ['Object','Handshake']){
 doc.mark.click();doc.markType.value=kind;doc.objectName.value='Package'
 doc.layer.onpointerdown({clientX:96,clientY:72,preventDefault(){}})
 const note=run('reviewExamples()[0]')
 assert.equal(note.kind,kind.toLowerCase())
 assert.equal(note.x,.25);assert.equal(note.y,.25)
 doc.unmark.click();assert.equal(run('reviewExamples().length'),0)
}
run("currentURL='blob:fixture';reset()")
assert.equal(doc.moments.children.length,0)
assert.equal(doc.layer.children.length,0)
assert.doesNotMatch(doc.brief.textContent,/sign|paper|shake hands/)
console.log('Studio sample, filters, overlay, zoom, expand, marking, export and reset passed')
run("currentURL=null;reset();seedDemo();studio.loaded()")
doc.moments.children.find(b=>b.children[1].children[0].textContent==='Handshake').click()
doc.v.paused=false
function playAt(t){
 doc.v.currentTime=t
 run('studio.clock('+t+')')
 assert(!doc.layer.children.some(e=>e.className==='spot'))
 return doc.layer.children.filter(e=>e.className==='follow').map(e=>e.style.cssText)
}
const start=playAt(4.1)
assert.equal(start.length,2)
assert.notDeepEqual(playAt(4.25),start)
assert.equal(playAt(5.6).length,0)
assert.equal(doc.selected.hidden,true)
doc.show.click()
const first=run('studio.tracked(4.1)')
assert(first.length>=2)
assert.notEqual(first[0].x,run('studio.tracked(4.15)')[0].x)
run("currentURL='blob:second';reset();studio.loaded()")
assert.equal(run('studio.tracked(4.1)').length,0)
console.log('Follow mode changes with frame time. No static notes during play or sample tracks on uploads.')
assert.throws(()=>run("pairEvents(sampleReview,'incorrect',20)"))
assert.throws(()=>run("importTracks({tracks:[[1,[[0,0,0,4,.5,.9]]]]},20)"))
assert.throws(()=>run("importTracks({tracks:[[1,[]],[0,[]]]},20)"))
assert.equal(run('pairEvents(sampleReview,sampleReview.video_sha256,20)[0].verified'),false)
assert.equal(run('pairEvents(sampleReview,sampleReview.video_sha256,20)[0].t'),4)
assert.equal(run("importTracks({tracks:[[1,[[0,0,0,.3,.5,.9]]]]},20)[0].boxes.length"),1)
assert.throws(()=>run("transferEvents({transfers:[{label:'book',x:0,y:0,scale:0,t:1,start:-1,end:3}]},20)"))
assert.equal(run("transferEvents({transfers:[{label:'book',x:.3,y:.4,scale:.1,t:1,start:0,end:2,verified:true}]},20)[0].verified"),false)
const proposal=(checks,pair=[7,9])=>run(`pairEvents({...sampleReview,candidates:[{answer:'handshake',t:1,x:.42,y:.45,scale:.25,pair:${JSON.stringify(pair)},checks:${JSON.stringify(checks)}}]},sampleReview.video_sha256,20)[0]`)
assert.equal(proposal(['B','B','A']).title,'Unclear contact')
assert.equal(proposal(['A','B','A']).votes,2)
assert.equal(proposal(['A','A','A']).verified,false)
assert.throws(()=>proposal(['A','A','A'],[1,1]))
assert.throws(()=>proposal(['A',42,'A']))
run("visible=false;gpuEvents=[{t:2,x:.45,y:.3,kind:'handshake',id:'gpu-1',votes:1},{t:6,x:.4,y:.3,kind:'handshake',id:'gpu-2',votes:3}];dirty=true;report()")
assert.match(doc.brief.textContent,/Possible handshake near 00:06/)
assert.doesNotMatch(doc.brief.textContent,/Possible handshake near 00:02/)
assert.equal(run('reel[0].t'),6)
run('studio.chapter(6)')
assert.equal(doc.selected.hidden,false)
run("currentURL=null;reset();seedDemo();studio.loaded();dirty=true;report();studio.chapter(4.1,'handshake')")
assert.equal(playAt(2.6).length,0)
assert.equal(playAt(4).length,2)
assert.equal(playAt(7).length,0)
console.log('Review priority, highlight reel timing and automatic overlay cleanup passed.')
