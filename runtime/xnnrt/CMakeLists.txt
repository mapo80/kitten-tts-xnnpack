# xnnrt: static library. Requires XNNPACK and pthreadpool:
#   - either as CMake targets named XNNPACK and pthreadpool (e.g. XNNPACK added with
#     add_subdirectory before this directory, as tests/native does and as a TFLite-free WASM
#     build would do),
#   - or as include directories + libraries given with XNNRT_XNNPACK_INCLUDE_DIR,
#     XNNRT_PTHREADPOOL_INCLUDE_DIR and XNNRT_XNNPACK_LIBRARIES (full link list: XNNPACK,
#     microkernels-prod, pthreadpool, cpuinfo, ... in link order).
cmake_minimum_required(VERSION 3.16)
project(xnnrt CXX)

add_library(xnnrt STATIC
  src/compat.cpp
  src/interpreter.cpp
  src/kernels.cpp
  src/model_reader.cpp
  src/partition.cpp
  src/thread_pool.cpp
  src/xnnpack_delegate.cpp
)
target_compile_features(xnnrt PUBLIC cxx_std_17)
target_include_directories(xnnrt
  PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
          ${CMAKE_CURRENT_SOURCE_DIR}/third_party/flatbuffers/include
          ${CMAKE_CURRENT_SOURCE_DIR}/third_party/tflite)
# The WASM build has no FMA: never contract a*b+c in xnnrt's own float code (kernels.cpp also
# forces this with a pragma).
target_compile_options(xnnrt PRIVATE -ffp-contract=off)

if(TARGET XNNPACK AND TARGET pthreadpool)
  target_link_libraries(xnnrt PUBLIC XNNPACK pthreadpool)
else()
  if(NOT XNNRT_XNNPACK_INCLUDE_DIR OR NOT XNNRT_PTHREADPOOL_INCLUDE_DIR)
    message(FATAL_ERROR "xnnrt: XNNPACK/pthreadpool targets not found; set "
                        "XNNRT_XNNPACK_INCLUDE_DIR, XNNRT_PTHREADPOOL_INCLUDE_DIR and "
                        "XNNRT_XNNPACK_LIBRARIES")
  endif()
  target_include_directories(xnnrt PRIVATE ${XNNRT_XNNPACK_INCLUDE_DIR}
                                           ${XNNRT_PTHREADPOOL_INCLUDE_DIR})
  target_link_libraries(xnnrt PUBLIC ${XNNRT_XNNPACK_LIBRARIES})
endif()
