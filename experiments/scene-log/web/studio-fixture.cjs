// Exercise the production scripts with a lightweight media and DOM adapter.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const read=file=>fs.readFileSync(__dirname+'/'+file,'utf8')
module.exports=function studioFixture(hash=''){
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
 Worker:class{postMessage(){}},location:{hash},ResizeObserver:class{observe(){}},setInterval(){},setTimeout,clearTimeout,performance})
for(const [,file] of html.matchAll(/<script src="([^"]+)"/g))vm.runInContext(read(file),c,{filename:file})
const run=code=>vm.runInContext(code,c)
return {doc,c,run,el}
}
