// Copyright 2020-2025 The TensorFlow Authors; modifications for xnnrt. Apache License 2.0.
//
// Internal interface of the XNNPACK delegate port (xnnpack_delegate.cpp), a reduced copy of
// tensorflow/lite/delegates/xnnpack/xnnpack_delegate.cc (TFLite v2.20.0, after
// tests/native/patch_tflite_delegate.py). The interpreter (interpreter.cpp) drives it exactly as tflite::Subgraph
// drives a TfLiteDelegate:
//   1. PrepareOpsToDelegate()          == DelegatePrepare() before ReplaceNodeSubsets...()
//   2. per partition SubgraphInit()     == kSubgraphRegistration.init   (builds the XNNPACK
//                                          subgraph and runtime, packs the weights)
//   3. SubgraphPrepare()                == kSubgraphRegistration.prepare (reshape)
//   4. SubgraphInvoke()                 == kSubgraphRegistration.invoke  (setup + invoke)
#pragma once

#include <cstdint>
#include <memory>

#include "compat.hpp"

// Same values as tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h.
#define TFLITE_XNNPACK_DELEGATE_FLAG_QS8 0x00000001
#define TFLITE_XNNPACK_DELEGATE_FLAG_QU8 0x00000002
#define TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16 0x00000004
#define TFLITE_XNNPACK_DELEGATE_FLAG_DYNAMIC_FULLY_CONNECTED 0x00000008
#define TFLITE_XNNPACK_DELEGATE_FLAG_VARIABLE_OPERATORS 0x00000010
#define TFLITE_XNNPACK_DELEGATE_FLAG_TRANSIENT_INDIRECTION_BUFFER 0x00000020
#define TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS 0x00000040
#define TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_SUBGRAPH_RESHAPING 0x00000080
#define TFLITE_XNNPACK_DELEGATE_FLAG_SLOW_CONSISTENT_ARITHMETIC 0x00000200
#define TFLITE_XNNPACK_DELEGATE_FLAG_DISABLE_SUBGRAPH_RESHAPING 0x00000400

namespace xnnrt {
namespace delegate {

// Subset of TfLiteXNNPackDelegateOptions that the production code sets
// (TfLiteXNNPackDelegateOptionsDefault() + num_threads + flags); no weight cache.
struct DelegateOptions {
  int32_t num_threads = 0;
  uint32_t flags = 0;
  uint32_t runtime_flags = 0;
  // External pthreadpool_t (xnnrt::ThreadPool), not owned: plays the role of the thread pool the
  // original takes from the TfLiteContext (CpuBackendContext::get_xnnpack_threadpool()).
  void* threadpool = nullptr;
};

// TfLiteDelegateParams.
struct DelegateParams {
  tfl::TfLiteIntArray* nodes_to_replace;
  tfl::TfLiteIntArray* input_tensors;
  tfl::TfLiteIntArray* output_tensors;
};

class Delegate;
struct DelegateDeleter {
  void operator()(Delegate* d) const;
};
using DelegatePtr = std::unique_ptr<Delegate, DelegateDeleter>;

// TfLiteXNNPackDelegateCreate(): xnn_initialize, workspace, thread pool. nullptr on failure.
DelegatePtr CreateDelegate(const DelegateOptions& options);
// Thread pool used by the XNNPACK runtimes (nullptr when single-threaded).
void* DelegateThreadPool(Delegate* d);

// Delegate::PrepareOpsToDelegate(): nodes the delegate claims (caller frees). nullptr = error.
tfl::TfLiteIntArray* PrepareOpsToDelegate(Delegate* d, tfl::TfLiteContext* context);

// kSubgraphRegistration callbacks. SubgraphInit returns nullptr on failure.
void* SubgraphInit(tfl::TfLiteContext* context, Delegate* d, const DelegateParams* params);
tfl::TfLiteStatus SubgraphPrepare(tfl::TfLiteContext* context, void* subgraph);
tfl::TfLiteStatus SubgraphInvoke(tfl::TfLiteContext* context, void* subgraph);
void SubgraphFree(void* subgraph);

}  // namespace delegate
}  // namespace xnnrt
