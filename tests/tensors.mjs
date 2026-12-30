// Compare every named tensor with the ONNX node of the same number.
// Usage: node tests/tensors.mjs [--simd] [--profile]. Needs tests/probe.sh and conversion/reference.py.
import { strict as assert } from 'node:assert'
import { readFile } from 'node:fs/promises'
import { floats, snr } from './signal.mjs'

const init=(await import(process.argv.includes('--simd') ? '../build/probe.mjs' : '../build/probe-relaxed.mjs')).default

const dir='build/reference/'
const cases=JSON.parse(await readFile(dir+'cases.json'))
const {ids,style,tensors}=cases.find(c=>c.tensors)
const m=await init(), model=await readFile('models/kitten-it.tflite')
const p=m._model_buffer(model.length)
m.HEAPU8.set(model,p)
const steps=m._probe_open(p,model.length)
assert.ok(steps)
const input=m._malloc(4*(153+256))
m.HEAP32.set(ids,input/4)
m.HEAPF32.set(style,input/4+153)
assert.ok(m._encode(input,ids.length,input+4*153))
for (let i=0;i<4;i++) assert.equal(m._decode(i),1)

// The excitation integrates the pitch and amplifies its rounding error. Then the
// phase of a silent bin can fall on either side of the +-pi cut, as in ONNX.
// It is compared on the circle, and the noise branch after it has a looser bound.
const bound=node=>node<2372 ? 75 : node<=2407 ? 45 : node<3397 ? 20 : 35
let seen=0
for (let i=0;i<steps;i++) {
  const node=m.UTF8ToString(m._probe_name(i))
  if (!tensors[node]) continue
  const [rows,cols,step]=tensors[node]
  let expected=await floats(dir+'tensors/'+node+'.f32')
  assert.equal(m._probe_size(i),rows*cols,node)
  const at=m._probe_data(i)/4
  let actual=new Float32Array(expected.length)
  for (let t=0,o=0;t<rows;t+=step,o+=cols) actual.set(m.HEAPF32.subarray(at+t*cols,at+(t+1)*cols),o)
  if (node==='2407') {
    // [magnitude, phase] to real and imaginary parts
    const complex=x=>x.map((v,k)=>k%22<11 ? v*Math.cos(x[k+11]) : x[k-11]*Math.sin(v))
    expected=complex(expected)
    actual=complex(actual)
  }
  const db=snr(expected,actual)
  const kind=m.UTF8ToString(m._probe_kind(i))
  assert.ok(db>=bound(+node),`${kind} ${node}: ${db.toFixed(1)} dB`)
  console.log(kind.padEnd(10),node.padEnd(5),`${rows}x${cols}`.padEnd(10),db.toFixed(1),'dB')
  seen++
}
assert.equal(seen,Object.keys(tensors).length)
console.log(seen,'tensors match the ONNX graph')

if (process.argv.includes('--profile')) {
  const total={}
  for (let i=0;i<steps;i++) {
    const kind=m.UTF8ToString(m._probe_kind(i))
    let best=Infinity
    for (let k=0;k<3;k++) best=Math.min(best,m._probe_time(i))
    total[kind]=(total[kind]??0)+best
  }
  console.table(Object.entries(total).sort((a,b)=>b[1]-a[1]).map(([kind,ms])=>({kind,ms:+ms.toFixed(2)})))
}
