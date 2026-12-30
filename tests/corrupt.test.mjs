import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import init from '../dist/kitten.mjs'

// loadSpeech checks SHA-256 first. The decoder must not rely on that.
test('damaged weights are refused while loading, without a trap',async()=>{
  const model=await readFile('models/kitten-it.tflite')
  const load=async change=>{
    const bytes=Buffer.from(model), m=await init(), p=m._model_buffer(bytes.length)
    change?.(bytes)
    m.HEAPU8.set(bytes,p)
    return m._init_model(p,bytes.length)
  }
  assert.equal(await load(),1)
  // Flip one bit per KiB. A window of 32 KiB always reaches compressed weights,
  // not only float constants, where any value is valid.
  for (let i=1;i<=16;i++) {
    const at=Math.floor(model.length*(.1+.05*i))
    assert.equal(await load(b=>{ for (let k=0;k<32;k++) b[at+1024*k]^=1<<i%8 }),0,'byte '+at)
  }
  assert.equal(await load(b=>b.fill(0,1e6,2e6)),0)
  assert.equal(await load(b=>b.fill(255,1e6,2e6)),0)
})
