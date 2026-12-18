const assert=require('node:assert/strict')
const {search}=require('./history.js')
const now=200000
function windowAt(at,action='moved',attrs={},camera='Driveway'){
  return {id:at,at,times:[0,5],camera,state:'Confirmed',
    items:[{object:'bin',action,detail:'Bin relocated',direction:'unknown',...attrs}]}
}
const bins=Array.from({length:7},(_,i)=>windowAt(now-1000+i*30))
const ask=(rows,q)=>search(rows,q,0,now)
const query='Did the garbage bin move in the past two days?'
const results=ask([...bins,windowAt(now-995),windowAt(1),{...windowAt(now-50),state:'Dismissed'}],query)
assert.equal(results.length,7)
assert.equal(results[0].evidence.length,2)
assert.equal(ask([windowAt(10),windowAt(15,'moved',{separate:true})],'bin').length,2)
const car={object:'car',detail:'Black car',direction:'reverse'}
const pair=[windowAt(10,'departed',car),windowAt(50,'arrived',{...car,direction:'forward'})]
const back='Did the black car back out and return forwards?'
assert.equal(ask(pair,back)[0].state,'Possible')
assert.equal(ask(pair,'Did the red car come back?').length,0)
pair.forEach(r=>r.items[0].asset='Car A')
assert.equal(ask(pair,back)[0].state,'Confirmed')
pair[1].camera='Other'
assert.equal(ask(pair,back).length,0)
assert.match(ask([windowAt(10,'moved',{asset:'Bin A',from:'porch',to:'curb'})],'Is the bin out of place?')[0].detail,/Differs/)
assert.equal(ask([windowAt(10,'exchange',{object:'person'})],'Did somebody exchange something?').length,1)
assert.equal(ask([windowAt(10,'walked',{object:'person',detail:'Walked beside a car'})],'People walking next to the car').length,1)
console.log('Event history checks passed')
assert.match(require('./history.js').brief(search(bins,'Tell me what happened')),/Bin relocated/)
