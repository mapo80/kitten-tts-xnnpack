// Durations and raw waveforms against the original ONNX, sample by sample.
// Needs conversion/reference.py, run with the weights of the tested model.
// With --simd, tests the module for engines without relaxed SIMD.
// With --native, checks the output of runtime/kitten/runner.cpp instead of WASM.
import { strict as assert } from 'node:assert'
import { readFile } from 'node:fs/promises'
import { engine } from '../lib/engine.mjs'
import { floats, snr } from './signal.mjs'

const dir='build/reference/'
const m=await (process.argv.includes('--simd') ? engine(false) : engine()), model=await readFile('models/kitten-it.tflite')
const ptr=m._model_buffer(model.length)
assert.ok(ptr)
m.HEAPU8.set(model,ptr)
assert.equal(m._init_model(ptr,model.length),1)
const native=process.argv.includes('--native')
const input=m._malloc(4*(153+256)), style=input+4*153
const cases=JSON.parse(await readFile(dir+'cases.json'))
let waves=0
// The network reads the raw phase of the excitation. Rounding can move a bin
// across the +-pi cut and change a single 25 ms frame. Allow that in 1% of the
// frames, not a spread of small errors.
function check(key,expected,actual) {
  assert.equal(expected.length,actual.length)
  const total=snr(expected,actual), frames=[]
  for (let i=0;i<expected.length;i+=600) {
    let signal=0, error=0
    for (let k=i;k<i+600;k++) {
      signal+=expected[k]**2
      error+=(expected[k]-actual[k])**2
    }
    frames.push([error,signal])
  }
  frames.sort((a,b)=>a[0]-b[0])
  const kept=frames.slice(0,Math.floor(frames.length*.99)), sum=k=>kept.reduce((s,f)=>s+f[k],0)
  const typical=10*Math.log10(sum(1)/sum(0))
  console.log(key.padEnd(14),actual.length,'samples',total.toFixed(1),'dB, 99% of frames',typical.toFixed(1),'dB')
  assert.ok(total>25 && typical>35,key)
  waves++
}
for (const c of cases) {
  if (native && !c.waveform) continue
  const expected=c.waveform && await floats(dir+c.key+'.f32')
  if (native) {
    const out=await floats(dir+c.key+'.out'), n=c.ids.length
    assert.deepEqual([...new Int32Array(out.buffer,0,n)],c.durations,c.key)
    check(c.key,expected,out.subarray(n))
    continue
  }
  m.HEAP32.set(c.ids,input/4)
  m.HEAPF32.set(c.style,style/4)
  const frames=m._encode(input,c.ids.length,style)
  assert.equal(frames,c.durations.reduce((a,b)=>a+b),c.key)
  const d=m._durations()/4
  assert.deepEqual([...m.HEAP32.subarray(d,d+c.ids.length)],c.durations,c.key)
  if (!c.waveform) continue
  for (let i=0;i<4;i++) assert.equal(m._decode(i),1)
  const w=m._waveform()/4
  assert.ok(w)
  check(c.key,expected,m.HEAPF32.subarray(w,w+frames*600))
}
console.log(native ? waves : cases.length,'duration vectors identical.',waves,'waveforms match. WASM heap',m.HEAPU8.length,'bytes')
