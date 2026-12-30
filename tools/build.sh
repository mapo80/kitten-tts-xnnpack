#!/bin/sh
# Build the speech runtime and, when the SDK is present, the general TFLite runner.
set -eu
cd "$(dirname "$0")/.."
sdk=${1:-build/xnnpack}
dest=dist
k=runtime/kitten
mkdir -p "$dest" build

# speech NAME KERNEL FLAGS. The microkernels are built at -O3 and need no library.
speech() {
  name=$1 kernel=$2
  shift 2
  emcc -c -O3 -flto -msimd128 "$@" -fno-slp-vectorize -DNDEBUG -I$k/xnnpack "$k/xnnpack/$kernel.c" -o "build/$name.o"
  em++ -std=c++20 -O2 -flto -msimd128 "$@" -DNDEBUG -ffp-contract=off -fno-exceptions \
   -I$k/include $k/web.cpp "build/$name.o" \
   -sALLOW_MEMORY_GROWTH -sMEMORY_GROWTH_GEOMETRIC_STEP=0 -sMALLOC=emmalloc -sFILESYSTEM=0 \
   -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker,node --closure 1 \
   -sEXPORTED_FUNCTIONS=_malloc,_free -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAPF32 \
   -o "$dest/$name.mjs"
}
speech kitten f32-gemm-5x16-wasmsimd-splat
speech kitten-relaxed f32-gemm-4x16-wasmrelaxedsimd-fma-loadsplat -mrelaxed-simd
# lib/engine.mjs loads either module with the same JavaScript.
sed 's/kitten-relaxed\.wasm/kitten.wasm/g' "$dest/kitten-relaxed.mjs" | cmp - "$dest/kitten.mjs"
rm "$dest/kitten-relaxed.mjs"

[ -d "$sdk" ] || exit 0
# Keep the general operator set and Node filesystem outside the speech binary.
x=runtime/xnnrt
em++ -std=c++20 -O3 -flto -msimd128 -DNDEBUG -ffp-contract=off -fno-exceptions \
 -I"$x/third_party/tflite" -I"$x/third_party/flatbuffers/include" \
 -I"$x/include" -I"$x/src" -I"$sdk/include" runtime/xnnrt-run.cpp "$x"/src/*.cpp \
 -L"$sdk/lib" -lXNNPACK -lxnnpack-microkernels-prod -lpthreadpool -lcpuinfo \
 -sALLOW_MEMORY_GROWTH -sNODERAWFS -sEXIT_RUNTIME -sENVIRONMENT=node \
 -o "$dest/xnnrt-run.cjs"
