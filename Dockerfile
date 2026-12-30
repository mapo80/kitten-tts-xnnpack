# Global ARGs (before FROM)
ARG ENABLE_SIMD=ON
ARG ENABLE_THREADING=OFF

# Emscripten 7.0.4 (multi-arch index: linux/arm64 and linux/amd64), pinned by digest.
# The image ships CMake 3.28, git, wget, unzip and python3; only Ninja is missing.
FROM emscripten/emsdk:7.0.4@sha256:b464d7ebaa6bd9998343abb6d79151d7c4ad3ed652113dccb3d4bd33fe2b8f8d AS base

# No build ARGs here: the base and xnnpack-deps stages are then shared by all variants

# Set EMSCRIPTEN environment variable explicitly
ENV EMSCRIPTEN=/emsdk/upstream/emscripten

RUN apt-get update && apt-get install -y ninja-build && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# =============================================================================
# Stage 2a: XNNPACK dependencies (CACHED: no build args)
# XNNPACK 585e73e6 (the commit TensorFlow Lite 2.20.0 pins), pthreadpool c2ba5c50 (the commit
# XNNPACK 585e73e6 uses), cpuinfo de0ce7c7 and FXdiv b408327a (the commits TFLite 2.20.0 and
# XNNPACK 585e73e6 pin).
# =============================================================================
FROM base AS xnnpack-deps

WORKDIR /build

# XNNPACK at a specific commit (shallow clone to avoid TLS failures on large repo)
RUN git clone --depth 1 https://github.com/google/XNNPACK.git xnnpack_source && \
    cd xnnpack_source && \
    git fetch --depth 1 origin 585e73e63cb35c8a416c83a48ca9ab79f7f7d45e && \
    git checkout 585e73e63cb35c8a416c83a48ca9ab79f7f7d45e

RUN wget -q https://github.com/google/pthreadpool/archive/c2ba5c50bb58d1397b693740cf75fad836a0d1bf.zip && \
    unzip -q c2ba5c50bb58d1397b693740cf75fad836a0d1bf.zip && \
    mv pthreadpool-c2ba5c50bb58d1397b693740cf75fad836a0d1bf pthreadpool-source && \
    rm c2ba5c50bb58d1397b693740cf75fad836a0d1bf.zip && \
    wget -q https://github.com/pytorch/cpuinfo/archive/de0ce7c7251372892e53ce9bc891750d2c9a4fd8.zip && \
    echo "ae356c4c0c841e20711b5e111a1ccdec9c2f3c1dd7bde7cfba1bed18d6d02459  de0ce7c7251372892e53ce9bc891750d2c9a4fd8.zip" | sha256sum -c - && \
    unzip -q de0ce7c7251372892e53ce9bc891750d2c9a4fd8.zip && \
    mv cpuinfo-de0ce7c7251372892e53ce9bc891750d2c9a4fd8 cpuinfo-source && \
    rm de0ce7c7251372892e53ce9bc891750d2c9a4fd8.zip && \
    wget -q https://github.com/Maratyszcza/FXdiv/archive/b408327ac2a15ec3e43352421954f5b1967701d1.zip && \
    echo "ab7dfb08829bee33dca38405d647868fb214ac685e379ec7ef2bebcd234cd44d  b408327ac2a15ec3e43352421954f5b1967701d1.zip" | sha256sum -c - && \
    unzip -q b408327ac2a15ec3e43352421954f5b1967701d1.zip && \
    mv FXdiv-b408327ac2a15ec3e43352421954f5b1967701d1 fxdiv-source && \
    rm b408327ac2a15ec3e43352421954f5b1967701d1.zip

# =============================================================================
# Stage 2b: Build XNNPACK, pthreadpool and cpuinfo for WASM (uses cached deps)
# Same options and compile flags as the former TensorFlow Lite build (docker/xnnpack/CMakeLists.txt),
# plus -fno-slp-vectorize (below)
# =============================================================================
FROM xnnpack-deps AS xnnpack-builder

# Re-declare ARGs for this stage
ARG ENABLE_SIMD=ON
ARG ENABLE_THREADING=OFF
# Test-only extra compile flags for XNNPACK, pthreadpool and cpuinfo (empty in production), e.g.
# "-finstrument-functions-after-inlining" for tools/verify/xnn-trace (which kernels a model runs).
ARG XNNPACK_EXTRA_CFLAGS=""
# OFF builds the whole XNNPACK (only for tools/verify/xnn-trace, which finds what the models use).
ARG XNNPACK_TRIM=ON

WORKDIR /build

# XNNPACK patches (WASM build fixes, then size patches)
RUN cp -r /build/xnnpack_source /build/xnnpack_patched
COPY docker/patch_xnnpack.py /tmp/patch_xnnpack.py
RUN python3 /tmp/patch_xnnpack.py /build/xnnpack_patched
# Size patches (unused fp16 sin/cos fallback kernels on WebAssembly)
COPY docker/patch_xnnpack_size.py /tmp/patch_xnnpack_size.py
RUN python3 /tmp/patch_xnnpack_size.py /build/xnnpack_patched
# Only the operators, kernel tables and reference kernels the shipped models use; the rest
# reports "unsupported" when a model is loaded (lists and rules in the script)
COPY docker/patch_xnnpack_trim.py /tmp/patch_xnnpack_trim.py
RUN if [ "${XNNPACK_TRIM}" = "ON" ]; then python3 /tmp/patch_xnnpack_trim.py /build/xnnpack_patched; \
    else echo "=== XNNPACK not trimmed (XNNPACK_TRIM=${XNNPACK_TRIM}) ==="; fi

# pthreadpool: real threads in the pthread build (shim otherwise)
COPY docker/patch_pthreadpool.py /tmp/patch_pthreadpool.py
RUN python3 /tmp/patch_pthreadpool.py /build/pthreadpool-source

COPY docker/xnnpack/CMakeLists.txt /build/xnnpack-wasm/CMakeLists.txt

WORKDIR /build/xnnpack_build

# Threading mode:
# - Threading ON: -pthread, pthreadpool with real threads
# - Threading OFF: pthreadpool shim (single thread)
# -fno-slp-vectorize: XNNPACK's kernels are vectorized by hand. The SLP vectorizer of clang 24
# (Emscripten 7) also packs the scalar pointer arithmetic around them into v128 (in the
# igemm kernel of the corner model it turned 7 scalar selects into 4 i32x4.extract_lane,
# 3 i32x4.splat and 3 selects): 8-9% slower in that kernel, +1.4-2% on
# detectSegmentationCorners in simd. Same outputs; without SIMD (nosimd) there is nothing to
# pack and the flag changes nothing.
RUN SIMD_OPT="" && THREAD_OPT="" && \
    if [ "${ENABLE_SIMD}" = "ON" ]; then SIMD_OPT="-msimd128"; fi && \
    if [ "${ENABLE_THREADING}" = "ON" ]; then THREAD_OPT="-pthread"; fi && \
    echo "=== XNNPACK Build Configuration: SIMD=${ENABLE_SIMD} THREADING=${ENABLE_THREADING} ===" && \
    cmake /build/xnnpack-wasm \
    -DCMAKE_TOOLCHAIN_FILE=/emsdk/upstream/emscripten/cmake/Modules/Platform/Emscripten.cmake \
    -DCMAKE_BUILD_TYPE=MinSizeRel \
    -DCMAKE_SYSTEM_NAME=Emscripten \
    -DCMAKE_SYSTEM_PROCESSOR=wasm32 \
    -DXNNPACK_SOURCE_DIR=/build/xnnpack_patched \
    -DCPUINFO_SOURCE_DIR=/build/cpuinfo-source \
    -DFXDIV_SOURCE_DIR=/build/fxdiv-source \
    -DPTHREADPOOL_SOURCE_DIR=/build/pthreadpool-source \
    -DPTHREADPOOL_EMSCRIPTEN_THREADS=${ENABLE_THREADING} \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_POLICY_DEFAULT_CMP0177=NEW \
    -DXNNPACK_LIBRARY_TYPE=static \
    -DXNNPACK_BUILD_TESTS=OFF \
    -DXNNPACK_BUILD_BENCHMARKS=OFF \
    -DXNNPACK_ENABLE_ASSEMBLY=OFF \
    -DXNNPACK_ENABLE_MEMOPT=OFF \
    -DXNNPACK_ENABLE_SPARSE=OFF \
    -DXNNPACK_ENABLE_JIT=OFF \
    -DXNNPACK_USE_SYSTEM_LIBS=OFF \
    -DXNNPACK_TARGET_PROCESSOR=wasm \
    -DXNN_ENABLE_ASSEMBLY=OFF \
    -DXNN_ENABLE_AVX=OFF \
    -DXNN_ENABLE_AVX2=OFF \
    -DXNN_ENABLE_AVX512F=OFF \
    -DXNN_ENABLE_AVX512SKX=OFF \
    -DXNN_ENABLE_AVX512AMX=OFF \
    -DXNN_ENABLE_AVX512FP16=OFF \
    -DXNN_ENABLE_AVX512VNNIGFNI=OFF \
    -DXNN_ENABLE_AVXVNNI=OFF \
    -DXNN_ENABLE_AVXVNNIINT8=OFF \
    -DXNN_ENABLE_FMA3=OFF \
    -DXNN_ENABLE_F16C=OFF \
    -DXNN_ENABLE_SSE=OFF \
    -DXNN_ENABLE_SSE2=OFF \
    -DXNN_ENABLE_SSE3=OFF \
    -DXNN_ENABLE_SSSE3=OFF \
    -DXNN_ENABLE_SSE41=OFF \
    -DXNN_ENABLE_SSE42=OFF \
    -DXNN_ENABLE_ARM_FP16_SCALAR=OFF \
    -DXNN_ENABLE_ARM_FP16_VECTOR=OFF \
    -DXNN_ENABLE_ARM_BF16=OFF \
    -DXNN_ENABLE_ARM_DOTPROD=OFF \
    -DXNN_ENABLE_ARM_I8MM=OFF \
    -DXNN_ENABLE_WASM_SIMD=${ENABLE_SIMD} \
    -DXNN_ENABLE_WASM_RELAXED_SIMD=${ENABLE_SIMD} \
    -DXNNPACK_ENABLE_WASM_SIMD=${ENABLE_SIMD} \
    -DXNNPACK_ENABLE_WASM_RELAXED_SIMD=${ENABLE_SIMD} \
    -DCPUINFO_BUILD_TOOLS=OFF \
    -DCPUINFO_BUILD_UNIT_TESTS=OFF \
    -DCPUINFO_BUILD_MOCK_TESTS=OFF \
    -DCPUINFO_BUILD_BENCHMARKS=OFF \
    -DCPUINFO_SUPPORTED_PLATFORM=ON \
    -DCPUINFO_LOG_LEVEL=error \
    -DCMAKE_CXX_FLAGS="-DNDEBUG -Os -fno-slp-vectorize ${SIMD_OPT} ${THREAD_OPT}${XNNPACK_EXTRA_CFLAGS:+ ${XNNPACK_EXTRA_CFLAGS}}" \
    -DCMAKE_C_FLAGS="-DNDEBUG -Os -fno-slp-vectorize ${SIMD_OPT} ${THREAD_OPT}${XNNPACK_EXTRA_CFLAGS:+ ${XNNPACK_EXTRA_CFLAGS}}" \
    -G Ninja && \
    ninja XNNPACK xnnpack-microkernels-prod pthreadpool cpuinfo

# cpuinfo: add the Emscripten init and clog objects missing from libcpuinfo.a
# (cpuinfo's CMake does not detect the Emscripten platform sources).
RUN CPUINFO_SRC_DIR=/build/cpuinfo-source && \
    CPUINFO_LIB=$(find /build/xnnpack_build -name "libcpuinfo.a" | head -1) && \
    CPUINFO_BUILD_DIR=$(dirname "$CPUINFO_LIB") && \
    CLOG_INCLUDE="$CPUINFO_SRC_DIR/deps/clog/include" && \
    emcc -c -O2 -I"$CLOG_INCLUDE" -DCLOG_LOG_TO_STDIO=1 -pthread \
        "$CPUINFO_SRC_DIR/deps/clog/src/clog.c" -o "$CPUINFO_BUILD_DIR/clog.o" && \
    emcc -c -O2 -I"$CPUINFO_SRC_DIR/include" -I"$CPUINFO_SRC_DIR/src" -I"$CLOG_INCLUDE" \
        -DCPUINFO_LOG_LEVEL=0 -pthread \
        "$CPUINFO_SRC_DIR/src/emscripten/init.c" -o "$CPUINFO_BUILD_DIR/emscripten_init.o" && \
    ar rcs "$CPUINFO_LIB" "$CPUINFO_BUILD_DIR/emscripten_init.o" "$CPUINFO_BUILD_DIR/clog.o" && \
    ar -t "$CPUINFO_LIB" | tail -3

# Libraries and headers for the module (xnnrt includes xnnpack.h and pthreadpool.h)
RUN mkdir -p /opt/xnnpack/lib /opt/xnnpack/include && \
    for lib in XNNPACK xnnpack-microkernels-prod pthreadpool cpuinfo; do \
        cp "$(find /build/xnnpack_build -name "lib${lib}.a" | head -1)" /opt/xnnpack/lib/; \
    done && \
    cp /build/xnnpack_patched/include/xnnpack.h /build/pthreadpool-source/include/pthreadpool.h \
       /opt/xnnpack/include/ && \
    ls -l /opt/xnnpack/lib /opt/xnnpack/include

# =============================================================================
# Stage 2c: Export XNNPACK libs only (for checking the XNNPACK build)
# =============================================================================
FROM scratch AS export-xnnpack-libs
COPY --from=xnnpack-builder /opt/xnnpack /xnnpack
