// All times are epoch seconds. Evidence windows only bound the time of an action.
const History = (() => {
  const colors = /\b(black|white|silver|grey|gray|red|green|blue|yellow|brown|orange)\b/i
  const clean = value => (value || '').toLowerCase().trim().replace(/grey/g,'gray')
  const vehicle = /^(car|truck)$/
  const labels = [
    ['bin', /\b(bins?|trash|garbage|rubbish|dumpster|waste|trashcans?)\b/],
    ['car', /\b(cars?|auto|sedan|suv)\b/], ['truck', /\btrucks?\b/],
    ['vehicle', /\bvehicles?\b/], ['person', /\b(people|persons?|pedestrians?|someone|somebody)\b/],
    ['door', /\bdoors?\b/], ['package', /\b(packages?|parcels?)\b/],
    ['bicycle', /\b(bicycles?|bikes?)\b/]
  ]
  const verbs = [
    ['exchange', /exchang|hand.?off|handed|pass(ed)? something/],
    ['departed', /\b(left|leave|leaving|depart\w*|back\w* out|pull\w* out|went away|drove away)\b/],
    ['arrived', /\b(enter\w*|arriv\w*|pull\w* in|parked|came in)\b/],
    ['walked', /\bwalk\w*/], ['opened', /\bopen\w*/], ['closed', /\bclos\w*/],
    ['moved', /\b(mov\w*|relocat\w*|reposition\w*|shift\w*)\b/]
  ]
  function parse(question, days, now) {
    const q = clean(question)
    const duration = q.match(/(?:past|last)\s+(\d+|one|two|three|a)\s*(days?|hours?|weeks?)\b/)
    let span = Number(days)*86400
    if (duration) {
      const n = Number(duration[1]) || ({one:1,two:2,three:3,a:1})[duration[1]]
      span = n * ({d:86400,h:3600,w:604800})[duration[2][0]]
    }
    const near = /near|next to|beside|alongside/.test(q)
    const object = near && /people|person|pedestrian|walk/.test(q) ? 'person' :
      labels.find(([,re])=>re.test(q))?.[0]
    const action = verbs.find(([,re])=>re.test(q))?.[0]
    const returns = /return|came back|come back|back in\b/.test(q)
    const location = /out of place|where is|where was|last seen/.test(q)
    const direction = /revers|backward|backed out/.test(q) ? 'reverse' :
      /forward/.test(q) ? 'forward' : ''
    const color = q.match(colors)?.[0]
    const free = !object && !action && !returns && !location && !direction && !color &&
      !/summary|summari[sz]e|what happened|activity|events|changes/.test(q) ? q : ''
    return {object, action, color, free, near, direction, returns, location,
      forward:/forward/.test(q), from:span?now-span:-Infinity, to:span?now:Infinity}
  }

  function build(rows) {
    const all = [], recent = new Map()
    for (const row of [...rows].sort((a,b)=>a.at-b.at)) {
      if (!['Confirmed','Suggested'].includes(row.state)) continue
      for (const e of row.items) {
        const id = clean(e.asset)
        const color = clean(e.color) || clean(e.detail.match(colors)?.[0])
        const event = {...e, id, color, at:row.at, end:row.at + row.times.at(-1)-row.times[0],
          camera:row.camera, state:row.state, evidence:[row.id]}
        const key = JSON.stringify([row.camera, row.state, e.object, id || color, e.action, e.direction])
        const prev = recent.get(key)
        // A split window can be one continuing action. Never merge two entries in one review.
        if (prev && event.at <= prev.end+1 && !prev.evidence.includes(row.id)
            && !e.separate && !(prev.to && e.from && clean(prev.to)!==clean(e.from))) {
          prev.end = Math.max(prev.end,event.end)
          prev.evidence.push(row.id)
          if (e.to) prev.to = e.to
        } else {
          recent.set(key,event)
          all.push(event)
        }
      }
    }
    return all
  }

  function search(rows, question='', days=0, now=Date.now()/1000) {
    const f = parse(question,days,now)
    const all = build(rows).filter(e=>e.at>=f.from && e.at<=f.to)
    function relevant(e) {
      if (f.object==='vehicle' ? !vehicle.test(e.object) : f.object && e.object!==f.object) return false
      if (f.color && e.color!==f.color) return false
      if (f.near && !/near|next to|beside|alongside|by the/.test(clean(e.detail))) return false
      if (f.near && /car|vehicle/.test(question.toLowerCase()) && !/car|truck|vehicle/.test(clean(e.detail))) return false
      return !f.free || clean([e.camera,e.id,e.detail,e.from,e.to].join(' ')).includes(f.free)
    }
    const matches = all.filter(relevant)
    if (f.returns) {
      const departures = new Map(), pairs = []
      for (const e of matches) {
        if (!vehicle.test(e.object)) continue
        const key = JSON.stringify([e.camera,e.object,e.id || e.color || '?',!!e.id])
        const prev = departures.get(key)
        if (e.action==='departed') departures.set(key,e)
        if (e.action!=='arrived' || !prev || e.at<prev.end) continue
        departures.delete(key)
        if (f.direction==='reverse' && prev.direction!=='reverse') continue
        if (f.forward && e.direction!=='forward') continue
        const verified = e.id && prev.state==='Confirmed' && e.state==='Confirmed'
        pairs.push({...e,at:prev.at,state:verified?'Confirmed':'Possible',
          detail:[prev.id||prev.color,prev.object,'departed ('+prev.direction+'), then arrived ('+
            e.direction+').',verified?'Same reviewed asset.':'Identity unverified.'].join(' '),
          evidence:prev.evidence.concat(e.evidence),arrival:e.at})
      }
      return pairs
    }
    if (f.location) {
      const latest = new Map()
      for (const e of matches) {
        const key = JSON.stringify([e.camera,e.object,e.id||e.color])
        const prior = latest.get(key)
        const baseline = prior?.baseline || e.from
        const place = e.action==='departed'?'outside view':e.to
        const change = !place || !baseline ? 'No location comparison.' :
          clean(place)===clean(baseline)?'Matches first location.':'Differs from first location.'
        latest.set(key,{...e,baseline,detail:[e.id||e.object,'·',baseline||'unknown','→',
          place||'unknown',change,e.id?'':'Identity unverified.'].join(' '),
          state:e.id && e.state==='Confirmed' && (!prior || prior.state==='Confirmed')?'Confirmed':'Possible',
          evidence:[...new Set([...(prior?.evidence||[]),...e.evidence])]})
      }
      return [...latest.values()]
    }
    return matches.filter(e=>(!f.action || e.action===f.action ||
      (f.action==='walked' && /walk/i.test(e.detail))) && (!f.direction || f.direction===e.direction))
  }
  function brief(events){
    if(!events.length)return 'No matching events recorded. Check unprocessed windows.'
    const groups=new Map()
    for(const e of events){
      const key=[e.camera,e.object,e.action,e.direction,e.state].join('|')
      if(!groups.has(key))groups.set(key,{e,count:0})
      groups.get(key).count++
    }
    const priority=e=>['exchange','departed','arrived','moved','opened','closed'].includes(e.action)?1:0
    return [...groups.values()].sort((a,b)=>priority(b.e)-priority(a.e)||b.count-a.count)
      .slice(0,4).sort((a,b)=>a.e.at-b.e.at)
      .map(({e,count})=>[e.state==='Confirmed'?'':'Unverified ·',e.camera+' ·',
        e.detail||[e.object,e.action].join(' '),count>1?'('+count+' logged events of this type)':''].filter(Boolean).join(' ')).join(' ')
  }
  return {build,search,parse,brief}
})()
if(typeof module!=='undefined')module.exports=History
