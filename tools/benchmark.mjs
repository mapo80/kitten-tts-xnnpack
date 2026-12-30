// Local end-to-end WAV timing, checked against the recorded output.
// The tablet and Chrome benchmarks run inside a different host.
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { strict as assert } from 'node:assert'
import { loadSpeech } from '../lib/speech.mjs'
import { relaxed } from '../lib/engine.mjs'

// The two WASM builds differ in the last bits. Relaxed SIMD may also round
// differently on other processors: only the plain build must match everywhere.
const build=relaxed ? 'relaxed' : 'simd'
const reference=JSON.parse(await readFile('benchmark/reference.json'))
const start=performance.now()
const speak=await loadSpeech('models')
const init=performance.now()-start
const runs=[]
let time=0, audio=0, matching=0
for (const [key,{text,wav}] of Object.entries(reference)) {
  const voice=key.split('-')[1]
  if (!runs.length) await speak(text,voice)
  const t=performance.now()
  const wave=await speak(text,voice)
  const ms=performance.now()-t
  const seconds=(wave.length-44)/48000
  const same=createHash('sha256').update(wave).digest('hex')===wav[build]
  if (!relaxed) assert.ok(same,key)
  matching+=same
  time+=ms
  audio+=seconds
  runs.push({key,ms,seconds,rtf:ms/(seconds*1000)})
}
console.log(JSON.stringify({node:process.version,arch:process.arch,build,init_ms:init,
  runs:runs.length,matching,audio_seconds:audio,mean_ms:time/runs.length,rtf:time/(audio*1000),cases:runs},null,2))
