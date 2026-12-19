// node web/replay-reviews.cjs saved-session.json next-scan.json
const fs=require('node:fs')
const {run,c}=require('./studio-fixture.cjs')('#machine')
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'))
const session=read(process.argv[2]),scan=read(process.argv[3])
c.reportToTest=scan.pairs||scan
c.cases=session.regressions
if(c.reportToTest.video_sha256!==session.video_sha256)throw Error('Recording mismatch')
const outcome=run('compareCorrections(cases,reportToTest,sceneSignals(reportToTest,signalTracks(reportToTest,[])))')
console.log(JSON.stringify({recording:session.video_sha256,localization:outcome},null,2))
if(!outcome.length||outcome.some(r=>!r.pass))process.exitCode=1
