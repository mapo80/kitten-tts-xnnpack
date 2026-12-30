// Hash raw signed waveform codes and int32 token durations before PCM rendering.
import { strict as assert } from 'node:assert'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import init from '../dist/kitten.mjs'

const run='build/calibration/'
const read = async f => JSON.parse(await readFile(f))
const expected = await read('lib/approved.json')
const reference = await read('benchmark/reference.json')
const m = await init()
const model = await readFile('models/kitten-it.tflite')
const hash = data => createHash('sha256').update(data).digest('hex')
assert.equal(hash(model),expected['kitten-it.tflite'])
const ptr=m._malloc(model.length)
assert.ok(ptr)
m.HEAPU8.set(model,ptr)
assert.equal(m._init_model(ptr,model.length),1)
const q=m._malloc(1024)
const cases=await read(run+'test.json')
assert.deepEqual(cases.map(c=>c.key),Object.keys(reference))
for(const {key,tokens:n} of cases) {
  const file=await readFile(run+key+'.in')
  assert.equal(file.readInt32LE(0),n)
  assert.ok(n>2 && n<=153)
  assert.equal(file.length,4+n*4+256)
  m.HEAPU8.set(file.subarray(4),q)
  const frames=m._encode(q,n,q+n*4)
  assert.ok(frames>0)
  for(let i=0;i<4;i++)assert.equal(m._decode(i),1)
  const w=m._waveform(),d=m._durations()
  assert.ok(w && d)
  const raw=Buffer.concat([m.HEAPU8.slice(d,d+4*n),m.HEAPU8.slice(w,w+frames*600)])
  assert.equal(hash(raw),reference[key].native,key)
  console.log(key,n,'durations and',frames*600,'samples match')
}
console.log(cases.length,'cases verified. Final WASM heap',m.HEAPU8.length,'bytes')
