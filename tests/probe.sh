#!/bin/sh
# Build the test programs: the instrumented executor of tests/tensors.mjs in both
# variants, and with AddressSanitizer build/conv*.cjs (convolutions) and
# build/model (damaged model files).
set -eu
cd "$(dirname "$0")/.."
k=runtime/kitten
mkdir -p build
variant() {
  suffix=$1 kernel=$k/xnnpack/$2.c
  shift 2
  emcc -c -O3 -msimd128 "$@" -DNDEBUG -I$k/xnnpack "$kernel" -o "build/gemm$suffix.o"
  em++ -std=c++20 -O2 -msimd128 "$@" -DNDEBUG -ffp-contract=off -fno-exceptions -I$k/include tests/probe.cpp "build/gemm$suffix.o" \
   -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sFILESYSTEM=0 -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=node \
   -sEXPORTED_FUNCTIONS=_malloc,_free -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAPF32,UTF8ToString \
   -o "build/probe$suffix.mjs"
  em++ -std=c++20 -O2 -msimd128 "$@" -ffp-contract=off -fsanitize=address tests/conv.cpp "build/gemm$suffix.o" \
   -sALLOW_MEMORY_GROWTH -sINITIAL_MEMORY=256MB -sENVIRONMENT=node -o "build/conv$suffix.cjs"
}
variant "" f32-gemm-5x16-wasmsimd-splat
variant -relaxed f32-gemm-4x16-wasmrelaxedsimd-fma-loadsplat -mrelaxed-simd
c++ -std=c++20 -O1 -g -fsanitize=address,undefined tests/model.cpp -o build/model
