import init from '../dist/kitten.mjs'

// A function that uses i8x16.relaxed_swizzle. Only engines with relaxed SIMD accept it.
const probe=new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,15,1,13,0,65,1,253,15,65,2,253,15,253,128,2,11])
export const relaxed=WebAssembly.validate(probe)

// Both modules compute the same graph and share one loader. The relaxed one
// uses fused multiply-add and is faster. Only the chosen file is read.
export const engine=(fused=relaxed)=>init({
  locateFile:(file,directory)=>directory+(fused && file==='kitten.wasm' ? 'kitten-relaxed.wasm' : file),
})
