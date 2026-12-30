// WebAssembly heap and time of one package, in a fresh process.
// node tools/memory.mjs [folder with dist, models and lib]
import { pathToFileURL } from 'node:url'

process.chdir(process.argv[2] ?? '.')
let memory
const instantiate=WebAssembly.instantiate
WebAssembly.instantiate=async (...args)=>{
  const result=await instantiate(...args)
  memory=Object.values((result.instance ?? result).exports).find(x=>x instanceof WebAssembly.Memory)
  return result
}
const { loadSpeech }=await import(pathToFileURL(process.cwd()+'/lib/speech.mjs'))
const speak=await loadSpeech('models')
const megabytes=()=>Math.round(memory.buffer.byteLength/1e5)/10
const rows=[{seconds:0,heap_mb:megabytes()}]
for (const text of [
  'Ciao!',
  'Il treno delle 17:45 parte dal binario tre.',
  'La colazione viene servita dalle sette alle dieci e mezza nella sala grande, poi il personale vi accompagna in giardino con piacere.',
]) {
  const wav=await speak(text)
  rows.push({text,seconds:Math.round((wav.length-44)/4800)/10,heap_mb:megabytes()})
}
console.log(JSON.stringify(rows,null,1))
