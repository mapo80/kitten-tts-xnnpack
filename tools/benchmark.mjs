// Local end-to-end WAV timing. The tablet benchmark runs inside a different host.
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { strict as assert } from 'node:assert'
import { loadSpeech } from '../lib/speech.mjs'

const read = async f => JSON.parse(await readFile(f))
const {cases}=await read('benchmark/summary.json')
const reference=await read('benchmark/reference.json')
const start=performance.now()
const speak=await loadSpeech('models')
const init=performance.now()-start
for (const voice of new Set(cases.map(c=>c.key.split('-')[1]))) await speak(cases[0].text,voice)
const runs=[]
let time=0, audio=0
for (const {key,text} of cases) {
  const t=performance.now()
  const wave=await speak(text,key.split('-')[1])
  const ms=performance.now()-t
  const seconds=(wave.length-44)/48000
  assert.equal(createHash('sha256').update(wave).digest('hex'),reference[key].wav,key)
  time+=ms
  audio+=seconds
  runs.push({key,ms,seconds,rtf:ms/(seconds*1000)})
}
console.log(JSON.stringify({node:process.version,arch:process.arch,init_ms:init,
  verified:runs.length,audio_seconds:audio,mean_ms:time/runs.length,rtf:time/(audio*1000),runs},null,2))
