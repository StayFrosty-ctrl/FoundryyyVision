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
assert.equal(doc.v.currentTime,4.1)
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
