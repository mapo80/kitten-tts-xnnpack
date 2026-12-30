#!/usr/bin/env node
import { parseArgs } from 'node:util'
import { writeFile } from 'node:fs/promises'

const usage = 'Usage: node bin/kitten.mjs --text "Ciao!" [--voice francesca] [--model-dir models] [--output speech.wav]'
try {
  const {values}=parseArgs({options:{
    text:{type:'string'}, voice:{type:'string',default:'francesca'},
    'model-dir':{type:'string',default:'models'}, output:{type:'string',default:'speech.wav'},
    help:{type:'boolean',short:'h'}
  }})
  if (values.help) console.log(usage)
  else {
    if (!values.text?.trim()) throw Error(usage)
    const {loadSpeech}=await import('../lib/speech.mjs')
    const start=performance.now()
    const speak=await loadSpeech(values['model-dir'])
    const ready=performance.now()
    const wav=await speak(values.text,values.voice)
    const ms=performance.now()-ready
    await writeFile(values.output,wav,{flag:'wx'})
    const duration=(wav.length-44)/48000
    console.log(JSON.stringify({output:values.output,voice:values.voice,seconds:duration,
      init_ms:Math.round(ready-start),synthesis_ms:Math.round(ms),rtf:+(ms/1000/duration).toFixed(4)}))
  }
} catch (error) {
  console.error(error.message)
  process.exitCode=1
}
