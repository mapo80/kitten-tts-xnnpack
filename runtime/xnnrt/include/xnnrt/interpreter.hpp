// xnnrt interpreter: loads a .tflite model, builds the XNNPACK runtime(s) exactly as the
// TensorFlow Lite 2.20 XNNPACK delegate does, and runs the remaining nodes on xnnrt kernels.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xnnrt/tensor.hpp"
#include "xnnrt/thread_pool.hpp"
#include "xnnrt/types.hpp"

namespace xnnrt {

struct Options {
  // XNNPACK threads, as segmentation.cpp's numThreads: n > 1 creates a pthreadpool of n threads
  // (the caller included); n <= 1 runs single-threaded (TfLiteXNNPackDelegateOptions::num_threads
  // = n > 1 ? n : 0). Ignored in Emscripten builds without pthreads.
  int num_threads = 1;
  // Shared thread pool (see thread_pool.hpp). When set, the XNNPACK runtimes use it and
  // num_threads is ignored (TFLite: a thread pool passed to the delegate through the context, so
  // that the delegate does not create its own); the interpreter keeps a reference to it.
  std::shared_ptr<ThreadPool> thread_pool;
  // XNNPACK delegate flags (TFLITE_XNNPACK_DELEGATE_FLAG_* values). When auto_flags is true
  // (default) they are computed like segmentation.cpp: QS8|QU8 if the model has any INT8/UINT8
  // tensor, plus ENABLE_LATEST_OPERATORS | ENABLE_SUBGRAPH_RESHAPING.
  bool auto_flags = true;
  uint32_t delegate_flags = 0;
  // false: do not use XNNPACK at all (every node on xnnrt kernels). Only for tests; nodes without
  // an xnnrt kernel make create() fail.
  bool use_xnnpack = true;
  // Like tflite::FlatBufferModel::BuildFromBuffer (used by segmentation.cpp), the model must carry
  // the "TFL3" file identifier. true accepts identifier-less flatbuffers (as built by TFLite's
  // own test utilities, loaded there through InterpreterBuilder(GetModel(...))). Tests only.
  bool allow_missing_identifier = false;
};

class Interpreter {
 public:
  // Copies the model bytes, verifies the flatbuffer (flatbuffers::Verifier), checks that every
  // operator/type combination is supported, delegates to XNNPACK, prepares all nodes and
  // allocates the tensors. Returns nullptr on failure, with the reason in *error and the failing
  // stage in *stage (CreateError::None on success).
  static std::unique_ptr<Interpreter> create(const void* model_data, size_t model_size,
                                             const Options& options = Options(), std::string* error = nullptr,
                                             CreateError* stage = nullptr);
  ~Interpreter();
  Interpreter(const Interpreter&) = delete;
  Interpreter& operator=(const Interpreter&) = delete;

  int inputCount() const;
  int outputCount() const;
  Tensor* input(int i);   // nullptr if out of range
  Tensor* output(int i);  // nullptr if out of range
  template <typename T>
  T* typedInput(int i) {
    Tensor* t = input(i);
    return t ? t->data<T>() : nullptr;
  }
  Tensor* tensor(int index);  // model tensor by index (as Interpreter::tensor)

  Status invoke();
  const std::string& lastError() const;

  // Diagnostics.
  // Execution plan, one entry per step: "D[n0,n1,...]" for an XNNPACK partition (model node
  // indices it replaced) or "n" for a node run by an xnnrt kernel. Same format as the test
  // helper that dumps TFLite's plan.
  std::vector<std::string> executionPlan() const;
  int xnnpackPartitions() const;
  // Threads used by the XNNPACK runtimes (1 if none; the shared pool's count if one was given).
  int threadCount() const;
  uint32_t delegateFlags() const;
  // Model nodes and their builtin operator names (e.g. "CONV_2D"), to read executionPlan().
  int nodeCount() const;
  const char* nodeOperator(int node_index) const;  // "" if out of range

  struct Impl;

 private:
  explicit Interpreter(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace xnnrt
