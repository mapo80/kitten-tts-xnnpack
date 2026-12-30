#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sdk=${1:-build/xnnpack}
dest=dist
x=runtime/xnnrt
mkdir -p "$dest"
em++ -std=c++20 -O3 -flto -msimd128 -DNDEBUG -ffp-contract=off -fno-exceptions \
 -I"$x/third_party/tflite" -I"$x/third_party/flatbuffers/include" \
 -Iruntime/kitten/include -I"$sdk/include" runtime/kitten/web.cpp \
 -L"$sdk/lib" -lXNNPACK -lxnnpack-microkernels-prod -lpthreadpool -lcpuinfo \
 -sALLOW_MEMORY_GROWTH -sFILESYSTEM=0 -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker,node \
 -sEXPORTED_FUNCTIONS=_malloc -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAP8 \
 -o "$dest/kitten.mjs"

# Keep the general operator set and Node filesystem outside the speech binary.
em++ -std=c++20 -O3 -flto -msimd128 -DNDEBUG -ffp-contract=off -fno-exceptions \
 -I"$x/third_party/tflite" -I"$x/third_party/flatbuffers/include" \
 -I"$x/include" -I"$x/src" -I"$sdk/include" runtime/xnnrt-run.cpp "$x"/src/*.cpp \
 -L"$sdk/lib" -lXNNPACK -lxnnpack-microkernels-prod -lpthreadpool -lcpuinfo \
 -sALLOW_MEMORY_GROWTH -sNODERAWFS -sEXIT_RUNTIME -sENVIRONMENT=node \
 -o "$dest/xnnrt-run.cjs"
