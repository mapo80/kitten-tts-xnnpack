# XNNPACK + pthreadpool + cpuinfo for the WASM module (Dockerfile stage xnnpack-builder).
#
# Reproduces how the TensorFlow Lite 2.20.0 CMake build compiled them before xnnrt replaced
# TFLite (same sources and commits, same options and compile flags):
#   - tensorflow/lite/CMakeLists.txt: CMAKE_POSITION_INDEPENDENT_CODE ON;
#   - tensorflow/lite/tools/cmake/modules/cpuinfo.cmake: cpuinfo added first, tools/tests off;
#   - tensorflow/lite/tools/cmake/modules/xnnpack.cmake: XNNPACK tests/benchmarks off, XNNPACK
#     adds pthreadpool from PTHREADPOOL_SOURCE_DIR.
# The objects of libXNNPACK.a, libxnnpack-microkernels-prod.a, libpthreadpool.a and
# libcpuinfo.a were byte-identical to those of the former TFLite stage (checked for the nosimd,
# simd and simd-threads variants when TFLite was removed, with Emscripten 3.1.74: see
# src/native/xnnrt/docs/DESIGN.md §12). Since then the sources are trimmed to the shipped models by
# docker/patch_xnnpack_trim.py (XNNPACK_TRIM=OFF builds the whole library).
cmake_minimum_required(VERSION 3.16)
project(xnnpack_wasm C CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CPUINFO_BUILD_TOOLS OFF CACHE BOOL "")
set(CPUINFO_BUILD_UNIT_TESTS OFF CACHE BOOL "")
set(CPUINFO_BUILD_MOCK_TESTS OFF CACHE BOOL "")
set(CPUINFO_BUILD_BENCHMARKS OFF CACHE BOOL "")
add_subdirectory(${CPUINFO_SOURCE_DIR} cpuinfo)

set(XNNPACK_BUILD_TESTS OFF CACHE BOOL "")
set(XNNPACK_BUILD_BENCHMARKS OFF CACHE BOOL "")
add_subdirectory(${XNNPACK_SOURCE_DIR} xnnpack)
