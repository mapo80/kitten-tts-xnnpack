// Copyright 2017-2025 The TensorFlow Authors; modifications for xnnrt. Apache License 2.0.
//
// xnnrt::Interpreter: the subset of tflite::Interpreter / tflite::Subgraph (TFLite 2.20.0,
// tensorflow/lite/core/subgraph.cc) used by document-scanner-wasm, with the XNNPACK delegate
// applied as segmentation.cpp does:
//   create(): read + verify the model (model_reader.cpp), delegate (ModifyGraphWithDelegate:
//             PrepareOpsToDelegate, PartitionGraphIntoIndependentNodeSubsets,
//             ReplaceNodeSubsetsWithDelegateKernels -> one XNNPACK runtime per partition),
//             then AllocateTensors (prepare every step in plan order until the first step whose
//             output shape is data-dependent, as PrepareOpsStartingAt).
//   invoke(): run the plan; steps after a data-dependent shape are prepared again right before
//             they run (Subgraph::InvokeImpl + PrepareOpsAndTensors).
// Memory: one buffer per non-constant tensor used by the plan (model inputs/outputs, partition
// inputs/outputs, tensors of xnnrt kernels), 64-byte aligned, with XNN_EXTRA_BYTES of slack.
// Tensors internal to an XNNPACK partition have no xnnrt buffer (XNNPACK plans them).
#include "xnnrt/interpreter.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "builtin_ops.hpp"
#include "compat.hpp"
#include "graph.hpp"
#include "kernels.hpp"
#include "partition.hpp"
#include "pthreadpool.h"
#include "xnnpack.h"
#include "xnnpack_delegate.hpp"

namespace xnnrt {

using namespace tfl;  // NOLINT

namespace {

constexpr size_t kAlignment = 64;  // tflite kDefaultTensorAlignment

// First kAlignment-aligned address in [p, p + kAlignment): pointer arithmetic on p, so the result
// keeps p's provenance (no integer-to-pointer cast).
uint8_t* AlignUp(uint8_t* p) {
  const size_t misalign = reinterpret_cast<uintptr_t>(p) % kAlignment;
  return misalign == 0 ? p : p + (kAlignment - misalign);
}

struct AlignedBuffer {
  std::unique_ptr<uint8_t[]> raw;
  uint8_t* ptr = nullptr;
  size_t capacity = 0;
  void reserve(size_t bytes) {
    if (bytes <= capacity && ptr) return;
    const size_t cap = bytes + XNN_EXTRA_BYTES;
    std::unique_ptr<uint8_t[]> r(new uint8_t[cap + kAlignment]);
    uint8_t* p = AlignUp(r.get());
    std::memset(p, 0, cap);
    raw = std::move(r);
    ptr = p;
    capacity = bytes;
  }
};

// One step of the execution plan (tflite::Subgraph::execution_plan_ entry).
struct Step {
  int node_index = -1;  // model node (kernel step), -1 for a delegate step
  const kernels::Kernel* kernel = nullptr;
  // Delegate step (TFLite's DELEGATE node: inputs/outputs = partition tensors).
  void* subgraph = nullptr;
  std::vector<int> replaced_nodes;
  TfLiteNode delegate_node;
  delegate::DelegateParams params{nullptr, nullptr, nullptr};
};

TfLiteIntArray* VecToArray(const std::vector<int>& v) {
  TfLiteIntArray* a = TfLiteIntArrayCreate(static_cast<int>(v.size()));
  for (size_t i = 0; i < v.size(); ++i) a->data[i] = v[i];
  return a;
}

}  // namespace

struct Interpreter::Impl {
  std::unique_ptr<uint8_t[]> model_raw;  // aligned copy of the model
  const uint8_t* model = nullptr;
  Graph graph;
  TfLiteContext context;
  // Shared pool given in Options (kept alive while the delegate's runtimes may use it).
  std::shared_ptr<ThreadPool> thread_pool;
  delegate::DelegatePtr xnn_delegate;
  uint32_t flags = 0;
  std::vector<int> execution_plan;  // node indices visible to the delegate (GetExecutionPlan)
  IntArrayUniquePtr plan_cache;
  std::vector<Step> steps;
  size_t first_unprepared_step = 0;  // steps >= this are prepared during invoke()
  std::vector<AlignedBuffer> storage;
  std::vector<std::unique_ptr<Tensor>> views;
  std::string error;

  ~Impl() {
    for (Step& s : steps) {
      if (s.subgraph) delegate::SubgraphFree(s.subgraph);
      TfLiteIntArrayFree(s.delegate_node.inputs);
      TfLiteIntArrayFree(s.delegate_node.outputs);
      TfLiteIntArrayFree(s.params.nodes_to_replace);
      if (s.kernel && s.kernel->free && s.node_index >= 0) s.kernel->free(graph.nodes[Ix(s.node_index)].node.user_data);
    }
    // Runtimes are deleted before the delegate (workspace, thread pool).
    steps.clear();
    xnn_delegate.reset();
  }

  static Impl* Self(const TfLiteContext* c) { return static_cast<Impl*>(c->impl_); }

  // --- TfLiteContext API used by the delegate port and the kernels -----------------------------
  static TfLiteStatus GetExecutionPlan(TfLiteContext* c, TfLiteIntArray** plan) {
    Impl* self = Self(c);
    self->plan_cache.reset(VecToArray(self->execution_plan));
    *plan = self->plan_cache.get();
    return kTfLiteOk;
  }
  static TfLiteStatus GetNodeAndRegistration(TfLiteContext* c, int node_index, TfLiteNode** node,
                                             TfLiteRegistration** reg) {
    Impl* self = Self(c);
    if (node_index < 0 || node_index >= static_cast<int>(self->graph.nodes.size())) return kTfLiteError;
    *node = &self->graph.nodes[Ix(node_index)].node;
    *reg = &self->graph.nodes[Ix(node_index)].reg;
    return kTfLiteOk;
  }
  static TfLiteStatus GetModelMetadata(const TfLiteContext* c, const char* name, const char** ptr, size_t* bytes) {
    const Impl* self = Self(c);
    auto it = self->graph.metadata.find(name);
    if (it == self->graph.metadata.end()) return kTfLiteError;
    *ptr = it->second.data();
    *bytes = it->second.size();
    return kTfLiteOk;
  }
  // printf-style: the attribute lets the compiler check the callers' formats.
  __attribute__((format(printf, 2, 3))) static void ReportError(TfLiteContext* c, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    Impl* self = Self(c);
    if (!self->error.empty()) self->error += "; ";
    self->error += buf;
  }
  // tflite::Subgraph::ResizeTensor + memory: (re)allocates the tensor's buffer if needed.
  static TfLiteStatus ResizeTensor(TfLiteContext* c, TfLiteTensor* t, TfLiteIntArray* new_size) {
    Impl* self = Self(c);
    if (t->allocation_type == kTfLiteMmapRo) {
      TfLiteIntArrayFree(new_size);
      ReportError(c, "attempt to resize a read-only tensor");
      return kTfLiteError;
    }
    if (t->dims != new_size) {
      TfLiteIntArrayFree(t->dims);
      t->dims = new_size;
    }
    const int index = static_cast<int>(t - self->graph.tensors.data());
    t->bytes = static_cast<size_t>(NumElements(t->dims)) * TfLiteTypeGetSize(t->type);
    self->Allocate(index);
    return kTfLiteOk;
  }

  void Allocate(int tensor_index) {
    TfLiteTensor& t = graph.tensors[Ix(tensor_index)];
    if (t.allocation_type == kTfLiteMmapRo) return;
    AlignedBuffer& b = storage[Ix(tensor_index)];
    b.reserve(t.bytes);
    t.data.raw = reinterpret_cast<char*>(b.ptr);
  }

  // --- Plan steps ---------------------------------------------------------------------------
  const TfLiteNode& StepNode(const Step& s) const {
    return s.node_index >= 0 ? graph.nodes[Ix(s.node_index)].node : s.delegate_node;
  }

  TfLiteStatus PrepareStep(Step& s, bool* dynamic) {
    TfLiteStatus status;
    if (s.node_index >= 0) {
      status = s.kernel->prepare(&context, &graph.nodes[Ix(s.node_index)].node);
    } else {
      status = delegate::SubgraphPrepare(&context, s.subgraph);
    }
    if (status != kTfLiteOk && status != kTfLiteOutputShapeNotKnown) return status;
    *dynamic = status == kTfLiteOutputShapeNotKnown;
    const TfLiteNode& node = StepNode(s);
    bool all_persistent = node.outputs->size > 0;
    for (int k = 0; k < node.outputs->size; ++k) {
      const int t = node.outputs->data[k];
      if (t < 0) continue;
      if (graph.tensors[Ix(t)].allocation_type == kTfLiteDynamic) *dynamic = true;
      if (graph.tensors[Ix(t)].allocation_type != kTfLitePersistentRo) all_persistent = false;
      if (!*dynamic) Allocate(t);
    }
    // TFLite kernels whose inputs are all constant/persistent mark their output
    // kTfLitePersistentRo and compute it inside Prepare (constant folding); later nodes read that
    // data in their own Prepare (e.g. RESHAPE's shape tensor). Same here.
    if (s.node_index >= 0 && all_persistent && !*dynamic) {
      TF_LITE_ENSURE_STATUS(s.kernel->eval(&context, &graph.nodes[Ix(s.node_index)].node));
    }
    return kTfLiteOk;
  }

  bool AllOutputsPersistent(const Step& s) const {
    const TfLiteNode& node = StepNode(s);
    if (node.outputs->size == 0) return false;
    for (int k = 0; k < node.outputs->size; ++k) {
      const int t = node.outputs->data[k];
      if (t < 0 || graph.tensors[Ix(t)].allocation_type != kTfLitePersistentRo) return false;
    }
    return true;
  }

  TfLiteStatus EvalStep(Step& s) {
    if (s.node_index >= 0) return s.kernel->eval(&context, &graph.nodes[Ix(s.node_index)].node);
    return delegate::SubgraphInvoke(&context, s.subgraph);
  }

  // Subgraph::ModifyGraphWithDelegate with the XNNPACK delegate.
  bool Delegate(const delegate::DelegateOptions& options) {
    xnn_delegate = delegate::CreateDelegate(options);
    if (!xnn_delegate) {
      error = "failed to initialize XNNPACK";
      return false;
    }
    IntArrayUniquePtr ops(delegate::PrepareOpsToDelegate(xnn_delegate.get(), &context));
    if (!ops) {
      if (error.empty()) error = "XNNPACK delegate: PrepareOpsToDelegate failed";
      return false;
    }
    std::vector<int> nodes_to_replace(ops->data, ops->data + ops->size);
    std::vector<NodeSubset> subsets;
    if (!nodes_to_replace.empty()) {
      PartitionGraphInfo info;
      info.num_tensors = static_cast<int>(graph.tensors.size());
      info.execution_plan = execution_plan;
      for (int idx : execution_plan) info.nodes.push_back(&graph.nodes[Ix(idx)].node);
      info.outputs = graph.outputs;
      PartitionGraphIntoIndependentNodeSubsets(info, nodes_to_replace, static_cast<int>(graph.nodes.size()), &subsets);
    } else {
      NodeSubset all;
      all.type = NodeSubset::kTfNonPartition;
      all.nodes = execution_plan;
      subsets.push_back(all);
    }
    // ReplaceNodeSubsetsWithDelegateKernels: kTfNonPartition nodes go back to the plan in order,
    // each kTfPartition becomes one delegate node whose init (Subgraph::Create) runs now.
    steps.clear();
    steps.reserve(graph.nodes.size());
    for (const NodeSubset& subset : subsets) {
      if (subset.type == NodeSubset::kTfNonPartition) {
        for (int n : subset.nodes) {
          Step s;
          s.node_index = n;
          steps.push_back(std::move(s));
        }
      } else if (subset.type == NodeSubset::kTfPartition) {
        Step s;
        s.replaced_nodes = subset.nodes;
        s.delegate_node.inputs = VecToArray(subset.input_tensors);
        s.delegate_node.outputs = VecToArray(subset.output_tensors);
        s.params.nodes_to_replace = VecToArray(subset.nodes);
        s.params.input_tensors = s.delegate_node.inputs;
        s.params.output_tensors = s.delegate_node.outputs;
        steps.push_back(std::move(s));
        Step& added = steps.back();
        added.subgraph = delegate::SubgraphInit(&context, xnn_delegate.get(), &added.params);
        if (!added.subgraph) {
          // TFLite would restore the original plan and run everything on its own kernels;
          // xnnrt has no kernels for the delegated operators, so this is a load error.
          error = "XNNPACK delegate failed to create a partition runtime: " + error;
          return false;
        }
      } else {
        error = "graph partitioning failed";
        return false;
      }
    }
    return true;
  }

  bool NoDelegatePlan() {
    steps.clear();
    for (int n : execution_plan) {
      Step s;
      s.node_index = n;
      steps.push_back(std::move(s));
    }
    return true;
  }

  // Binds kernels and checks every non-delegated node (load-time rejection).
  bool BindKernels() {
    for (Step& s : steps) {
      if (s.node_index < 0) continue;
      NodeRec& rec = graph.nodes[Ix(s.node_index)];
      s.kernel = kernels::FindKernel(rec.reg.builtin_code);
      const char* op = ::tflite::EnumNameBuiltinOperator(static_cast<::tflite::BuiltinOperator>(rec.reg.builtin_code));
      if (!s.kernel) {
        error = std::string("node ") + std::to_string(s.node_index) + " (" + op +
                ") is not taken by XNNPACK and xnnrt has no kernel for it";
        return false;
      }
      if (const char* msg = s.kernel->check(&context, &rec.node)) {
        error = std::string("node ") + std::to_string(s.node_index) + " (" + op +
                ") is not taken by XNNPACK and is not supported by xnnrt: " + msg;
        return false;
      }
      if (s.kernel->init) rec.node.user_data = s.kernel->init();
    }
    return true;
  }

  // Subgraph::AllocateTensors -> PrepareOpsStartingAt(0): prepare until the first step whose
  // outputs are dynamic (or kTfLiteOutputShapeNotKnown).
  bool AllocateTensors() {
    for (int t : graph.inputs) Allocate(t);
    first_unprepared_step = steps.size();
    for (size_t i = 0; i < steps.size(); ++i) {
      bool dynamic = false;
      if (PrepareStep(steps[i], &dynamic) != kTfLiteOk) {
        if (error.empty()) error = "prepare failed";
        error = "prepare of plan step " + std::to_string(i) + " failed: " + error;
        return false;
      }
      if (dynamic) {
        first_unprepared_step = i + 1;
        break;
      }
    }
    // Arena allocation of the tensors used by the prepared part of the plan.
    for (size_t i = 0; i < first_unprepared_step && i < steps.size(); ++i) {
      const TfLiteNode& node = StepNode(steps[i]);
      for (const TfLiteIntArray* a : {node.inputs, node.outputs})
        for (int k = 0; k < a->size; ++k)
          if (a->data[k] >= 0 && graph.tensors[Ix(a->data[k])].allocation_type != kTfLiteDynamic) Allocate(a->data[k]);
    }
    for (int t : graph.outputs)
      if (graph.tensors[Ix(t)].allocation_type != kTfLiteDynamic) Allocate(t);
    return true;
  }
};

// =================================================================================================
Interpreter::Interpreter(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Interpreter::~Interpreter() = default;

std::unique_ptr<Interpreter> Interpreter::create(const void* model_data, size_t model_size, const Options& options,
                                                 std::string* error, CreateError* stage) {
  if (stage) *stage = CreateError::None;
  auto fail_at = [&](CreateError at, const std::string& msg) -> std::unique_ptr<Interpreter> {
    if (error) *error = msg;
    if (stage) *stage = at;
    return nullptr;
  };
  // After the model is read, every failure is a preparation failure (ModifyGraphWithDelegate,
  // AllocateTensors in TFLite).
  auto fail = [&](const std::string& msg) { return fail_at(CreateError::Prepare, msg); };
  if (!model_data || model_size == 0) return fail_at(CreateError::InvalidModel, "empty model buffer");
  auto impl = std::make_unique<Impl>();
  // Aligned private copy (segmentation.cpp also copies the model into g_model_data).
  impl->model_raw.reset(new uint8_t[model_size + kAlignment]);
  uint8_t* aligned = AlignUp(impl->model_raw.get());
  std::memcpy(aligned, model_data, model_size);
  impl->model = aligned;
  std::string err;
  bool invalid_buffer = false;
  if (!ReadModel(impl->model, model_size, options.allow_missing_identifier, &impl->graph, &err, &invalid_buffer))
    return fail_at(invalid_buffer ? CreateError::InvalidModel : CreateError::Unsupported, err);

  Impl& m = *impl;
  m.storage.resize(m.graph.tensors.size());
  m.context.tensors = m.graph.tensors.data();
  m.context.tensors_size = m.graph.tensors.size();
  m.context.impl_ = &m;
  m.context.GetExecutionPlan = &Impl::GetExecutionPlan;
  m.context.GetNodeAndRegistration = &Impl::GetNodeAndRegistration;
  m.context.GetModelMetadata = &Impl::GetModelMetadata;
  m.context.ReportError = &Impl::ReportError;
  m.context.ResizeTensor = &Impl::ResizeTensor;
  for (size_t i = 0; i < m.graph.nodes.size(); ++i) m.execution_plan.push_back(static_cast<int>(i));

  if (options.use_xnnpack) {
    uint32_t flags = options.delegate_flags;
    if (options.auto_flags) {
      // segmentation.cpp loadSegmentationModel/loadOrientationModel: QS8|QU8 if the input or any
      // tensor is INT8/UINT8; plus ENABLE_LATEST_OPERATORS | ENABLE_SUBGRAPH_RESHAPING.
      bool has_int8 = false;
      for (const TfLiteTensor& t : m.graph.tensors)
        if (t.type == kTfLiteInt8 || t.type == kTfLiteUInt8) has_int8 = true;
      flags = has_int8 ? (TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | TFLITE_XNNPACK_DELEGATE_FLAG_QU8) : 0;
      flags |= TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS;
      flags |= TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_SUBGRAPH_RESHAPING;
    }
    m.flags = flags;
    delegate::DelegateOptions dopt;
    dopt.num_threads = options.num_threads > 1 ? options.num_threads : 0;
    dopt.flags = flags;
    if (options.thread_pool) {
      m.thread_pool = options.thread_pool;
      dopt.threadpool = m.thread_pool->pool_;
      dopt.num_threads = 0;  // not used with an external pool
    }
    if (!m.Delegate(dopt)) return fail(m.error);
  } else {
    m.NoDelegatePlan();
  }
  m.error.clear();
  if (!m.BindKernels()) return fail(m.error);
  m.error.clear();
  if (!m.AllocateTensors()) return fail(m.error);
  m.views.resize(m.graph.tensors.size());
  for (size_t i = 0; i < m.graph.tensors.size(); ++i) m.views[i] = std::make_unique<Tensor>(&m.graph.tensors[i]);
  return std::unique_ptr<Interpreter>(new Interpreter(std::move(impl)));
}

Status Interpreter::invoke() {
  Impl& m = *impl_;
  m.error.clear();
  for (size_t i = 0; i < m.steps.size(); ++i) {
    Step& s = m.steps[i];
    if (i >= m.first_unprepared_step) {
      bool dynamic = false;
      if (m.PrepareStep(s, &dynamic) != kTfLiteOk) {
        m.error = "prepare of plan step " + std::to_string(i) + " failed: " + m.error;
        return Status::Error;
      }
    }
    // TFLite kernels whose output was constant-folded in Prepare (kTfLitePersistentRo) are no-ops
    // at Invoke ("noop" in gather/strided_slice/tile/...): skip them too.
    if (s.node_index >= 0 && i < m.first_unprepared_step && m.AllOutputsPersistent(s)) continue;
    if (m.EvalStep(s) != kTfLiteOk) {
      m.error = "plan step " + std::to_string(i) + " failed: " + m.error;
      return Status::Error;
    }
  }
  return Status::Ok;
}

int Interpreter::inputCount() const { return static_cast<int>(impl_->graph.inputs.size()); }
int Interpreter::outputCount() const { return static_cast<int>(impl_->graph.outputs.size()); }
Tensor* Interpreter::input(int i) {
  if (i < 0 || i >= inputCount()) return nullptr;
  return impl_->views[Ix(impl_->graph.inputs[Ix(i)])].get();
}
Tensor* Interpreter::output(int i) {
  if (i < 0 || i >= outputCount()) return nullptr;
  return impl_->views[Ix(impl_->graph.outputs[Ix(i)])].get();
}
Tensor* Interpreter::tensor(int index) {
  if (index < 0 || index >= static_cast<int>(impl_->graph.tensors.size())) return nullptr;
  return impl_->views[Ix(index)].get();
}
const std::string& Interpreter::lastError() const { return impl_->error; }
uint32_t Interpreter::delegateFlags() const { return impl_->flags; }

std::vector<std::string> Interpreter::executionPlan() const {
  std::vector<std::string> out;
  for (const Step& s : impl_->steps) {
    if (s.node_index >= 0) {
      out.push_back(std::to_string(s.node_index));
    } else {
      std::string d = "D[";
      for (size_t i = 0; i < s.replaced_nodes.size(); ++i) d += (i ? "," : "") + std::to_string(s.replaced_nodes[i]);
      out.push_back(d + "]");
    }
  }
  return out;
}

int Interpreter::nodeCount() const { return static_cast<int>(impl_->graph.nodes.size()); }

const char* Interpreter::nodeOperator(int node_index) const {
  if (node_index < 0 || node_index >= nodeCount()) return "";
  return ::tflite::EnumNameBuiltinOperator(
      static_cast<::tflite::BuiltinOperator>(impl_->graph.nodes[Ix(node_index)].reg.builtin_code));
}

int Interpreter::threadCount() const {
  if (impl_->thread_pool) return impl_->thread_pool->threadCount();
  void* pool = delegate::DelegateThreadPool(impl_->xnn_delegate.get());
  return pool ? static_cast<int>(pthreadpool_get_threads_count(static_cast<pthreadpool_t>(pool))) : 1;
}

int Interpreter::xnnpackPartitions() const {
  int n = 0;
  for (const Step& s : impl_->steps) n += s.node_index < 0;
  return n;
}

// --- Tensor ---------------------------------------------------------------------------------------
DataType Tensor::type() const { return static_cast<DataType>(t_->type); }
const char* Tensor::name() const { return t_->name; }
int Tensor::numDims() const { return t_->dims->size; }
int Tensor::dim(int i) const { return (i >= 0 && i < t_->dims->size) ? t_->dims->data[i] : 0; }
const int* Tensor::dims() const { return t_->dims->data; }
size_t Tensor::numElements() const { return static_cast<size_t>(NumElements(t_->dims)); }
size_t Tensor::bytes() const { return t_->bytes; }
QuantParams Tensor::params() const { return QuantParams{t_->params.scale, t_->params.zero_point}; }
void* Tensor::data() { return t_->data.raw; }
const void* Tensor::data() const { return t_->data.raw_const; }
bool Tensor::typeIs(DataType expected) const { return type() == expected; }

}  // namespace xnnrt
