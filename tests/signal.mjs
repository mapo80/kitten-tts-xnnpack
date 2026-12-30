import { readFile } from 'node:fs/promises'

export async function floats(file) {
  const b=await readFile(file)
  return new Float32Array(b.buffer.slice(b.byteOffset,b.byteOffset+b.length))
}
export function snr(expected,actual) {
  let signal=0, error=0
  for (let i=0;i<expected.length;i++) {
    signal+=expected[i]**2
    error+=(expected[i]-actual[i])**2
  }
  return 10*Math.log10(signal/Math.max(error,1e-30))
}
