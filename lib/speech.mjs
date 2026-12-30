import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { Italian } from './italian.mjs'
import { engine } from './engine.mjs'

const it = new Italian()
const rate = 24000

export function tokenize(text, vocab) {
  let ipa = it.preProcessText(text).split(/([\s,.;:!?…-]+)/)
    .map(t => it.ipa(t).replaceAll('sː','S').replace(/([aeiou])s(?=ˈ?[aeiou])/g,'$1z'))
    .join('').trim()
  const chunks = []
  while (ipa) {
    const space = ipa.length <= 150 ? ipa.length : ipa.lastIndexOf(' ',150)
    const n = space < 1 ? 150 : space
    const symbols = [...ipa.slice(0,n)].filter(c => Object.hasOwn(vocab,c))
    if (symbols.length) chunks.push([0, ...symbols.map(c => vocab[c]), 10, 0])
    ipa = ipa.slice(n).trimStart()
  }
  if (!chunks.length) throw Error('No pronounceable text')
  return chunks
}

// One style vector per token count: offset and step rows, then 16-bit codes.
export function profile(data) {
  const table=data.buffer.slice(data.byteOffset,data.byteOffset+data.length)
  const head=new Float32Array(table,0,512), codes=new Uint16Array(table,2048)
  return tokens=>Float32Array.from({length:256},(_,j)=>head[j]+head[256+j]*codes[(tokens-1)*256+j])
}

function pcm(raw, durations) {
  const start = (durations[0]-1)*600
  const stop = raw.length-(durations.at(-1)-1)*600
  const samples = raw.slice(start,stop)
  const fade = Math.min(120,samples.length>>3)
  for (let i=0;i<fade;i++) {
    samples[i] *= i/fade
    samples[samples.length-1-i] *= i/fade
  }
  let peak=0, energy=0
  for (const x of samples) {
    peak=Math.max(peak,Math.abs(x))
    energy+=x*x
  }
  if (!peak) throw Error('Silent output')
  const gain=Math.min(.92/peak,.104/Math.sqrt(energy/samples.length))
  const out=Buffer.alloc(samples.length*2)
  samples.forEach((v,i)=>out.writeInt16LE(Math.round(32767*v*gain),i*2))
  return out
}

function wave(parts) {
  const size=parts.reduce((s,p)=>s+p.length,0)
  const header=Buffer.alloc(44)
  header.write('RIFF')
  header.writeUInt32LE(36+size,4)
  header.write('WAVEfmt ',8)
  header.writeUInt32LE(16,16)
  header.writeUInt16LE(1,20)
  header.writeUInt16LE(1,22)
  header.writeUInt32LE(rate,24)
  header.writeUInt32LE(rate*2,28)
  header.writeUInt16LE(2,32)
  header.writeUInt16LE(16,34)
  header.write('data',36)
  header.writeUInt32LE(size,40)
  return Buffer.concat([header,...parts])
}

export async function loadSpeech(directory) {
  // The graph executor assumes the exact trusted conversion. Keep the approved
  // checksums with the program, separate from the downloaded weights.
  const expected=JSON.parse(await readFile(new URL('./approved.json',import.meta.url)))
  async function asset(name) {
    if (!Object.hasOwn(expected,name)) throw Error('Unknown asset')
    const data=await readFile(join(directory,name))
    if (createHash('sha256').update(data).digest('hex')!==expected[name])
      throw Error('Checksum mismatch for '+name)
    return data
  }
  const [m,model,vocabulary]=await Promise.all([engine(),asset('kitten-it.tflite'),asset('vocab.json')])
  const p=m._model_buffer(model.length) // becomes working memory
  if (!p) throw Error('Out of memory')
  m.HEAPU8.set(model,p)
  if (!m._init_model(p,model.length)) throw Error('Model initialization failed')
  const input=m._malloc(4*(153+256)), style=input+4*153
  const vocab=JSON.parse(vocabulary)
  const profiles=new Map()
  return async function speak(text,voice='francesca') {
    if (!['francesca','alessandro','giorgio','davide'].includes(voice)) throw Error('Unknown voice')
    if (!profiles.has(voice)) profiles.set(voice,profile(await asset(voice+'.bin')))
    const row=profiles.get(voice)
    return wave(tokenize(text,vocab).map(ids=>{
      m.HEAP32.set(ids,input/4)
      m.HEAPF32.set(row(ids.length),style/4)
      const frames=m._encode(input,ids.length,style)
      if (!frames) throw Error('Encoder failed')
      for (let step=0;step<4;step++) if (!m._decode(step)) throw Error('Decoder failed')
      const w=m._waveform()/4, d=m._durations()/4
      if (!w || !d) throw Error('Incomplete XNNPACK plan or invalid output')
      return pcm(m.HEAPF32.subarray(w,w+frames*600),m.HEAP32.subarray(d,d+ids.length))
    }))
  }
}
