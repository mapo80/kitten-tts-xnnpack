import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { tokenize, loadSpeech } from '../lib/speech.mjs'
const read = async path => JSON.parse(await readFile(path))
const cases = await read('conversion/cases.json')
const vocab = await read('models/vocab.json')

test('all calibration and evaluation inputs match the recorded Italian token IDs', () => {
  for (const {text,ids} of cases) assert.deepEqual(tokenize(text,vocab),[ids],text)
})
test('long text respects the 153-token encoder boundary', () => {
  const chunks = tokenize('A'.repeat(320),vocab)
  assert.ok(chunks.length > 1)
  assert.ok(chunks.every(ids=>ids.length>3 && ids.length<=153))
  assert.throws(()=>tokenize('  ',vocab))
})
test('four voices, repeatable output and valid mono PCM',async()=>{
  const synth = await loadSpeech('models')
  const samples = new Set()
  for (const voice of ['alessandro','giorgio','francesca','davide']) {
    const wav = await synth('Ciao!',voice)
    assert.equal(wav.readUInt32LE(24),24000)
    assert.equal(wav.readUInt16LE(22),1)
    assert.equal(wav.readUInt32LE(40),wav.length-44)
    assert.ok(wav.subarray(44).some(Boolean))
    assert.deepEqual(await synth('Ciao!',voice),wav)
    samples.add(wav.toString('base64'))
  }
  assert.equal(samples.size,4)
  await assert.rejects(synth('Ciao!','invalid'))
})

test('corrupt model is rejected before inference', async t=>{
  const {mkdtemp,writeFile,rm,copyFile}=await import('node:fs/promises')
  const {tmpdir}=await import('node:os')
  const {join}=await import('node:path')
  const dir=await mkdtemp(join(tmpdir(),'kitten-'))
  t.after(()=>rm(dir,{recursive:true,force:true}))
  await copyFile('models/vocab.json',join(dir,'vocab.json'))
  await writeFile(join(dir,'kitten-it.tflite'),'truncated')
  await assert.rejects(loadSpeech(dir),/Checksum mismatch/)
})
