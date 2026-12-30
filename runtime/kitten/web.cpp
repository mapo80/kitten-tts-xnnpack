// Specialised TFLite interpreter for the verified local model. Use XNNPACK
// directly in WebAssembly, sharing the integer kernels with TFLite on macOS.
#include <emscripten.h>
#include <tensorflow/compiler/mlir/lite/schema/schema_generated.h>
#include <xnnpack.h>

#include <memory>
#include <string>

#include "kernels.h"

namespace {
using namespace kitten;
using namespace tflite;
using Bytes = vector<Q>;
struct Shape {
  int size;
  int dims[4];
};
struct Step {
  const Operator* op{};
  const char* name{};
  xnn_operator_t conv{};
  bool owner = true;
  vector<int> inputs;
  std::array<int, 2> outputs{};
  vector<int> release;
  ~Step() {
    if (owner && conv) xnn_delete_operator(conv);
  }
};
struct Graph {
  const SubGraph* graph;
  vector<TfLiteTensor> ts;
  vector<Shape> shapes;
  vector<Bytes> data, freeBuffers;
  vector<std::unique_ptr<Step>> steps;
  Bytes scratch;
  TfLiteContext ctx{};
  int executed = 0;
  TfLiteTensor& input(int i) { return ts[graph->inputs()->Get(i)]; }
  TfLiteTensor& output(int i) { return ts[graph->outputs()->Get(i)]; }
  void allocate(int id, int t, int w) {
    size_t bytes = size_t(t) * w * (ts[id].type == kTfLiteInt32 ? 4 : 1);
    auto& buf = data[id];
    if (buf.empty() && !freeBuffers.empty()) {
      auto pos = std::min_element(freeBuffers.begin(), freeBuffers.end(), [&](auto& a, auto& b) {
        return std::abs(L(a.capacity()) - L(bytes)) < std::abs(L(b.capacity()) - L(bytes));
      });
      buf.swap(*pos);
      freeBuffers.erase(pos);
    }
    buf.resize(bytes + XNN_EXTRA_BYTES);
    ts[id].data.raw = (char*)buf.data();
    ts[id].bytes = bytes;
    shapes[id] = {4, {1, 1, t, w}};
  }
  void set(int i, int t, int w, const void* src) {
    allocate(graph->inputs()->Get(i), t, w);
    if (src) memcpy(input(i).data.raw, src, input(i).bytes);
  }
  bool open(const Model* model, int g) {
    graph = model->subgraphs()->Get(g);
    size_t count = graph->tensors()->size();
    ts.resize(count);
    shapes.resize(count);
    data.resize(count);
    ctx.tensors = ts.data();
    vector<int> last(count, -1);
    for (size_t j = 0; j < count; j++) {
      auto t = graph->tensors()->Get(j);
      ts[j].type = t->type() == TensorType_INT32 ? kTfLiteInt32 : kTfLiteInt8;
      ts[j].dims = reinterpret_cast<TfLiteIntArray*>(&shapes[j]);
      shapes[j].size = t->shape()->size();
      if (shapes[j].size > 4) return false;
      std::copy(t->shape()->begin(), t->shape()->end(), shapes[j].dims);
      if (t->buffer()) {
        auto v = model->buffers()->Get(t->buffer())->data();
        ts[j].data.raw = (char*)v->data();
        ts[j].bytes = v->size();
      }
    }
    for (const auto op : *graph->operators()) {
      auto& s = *steps.emplace_back(std::make_unique<Step>());
      s.op = op;
      int x = op->inputs()->Get(0), y = op->outputs()->Get(0);
      s.inputs.push_back(op->inputs()->size());
      for (int i : *op->inputs()) {
        s.inputs.push_back(i);
        if (!graph->tensors()->Get(i)->buffer()) last[i] = steps.size() - 1;
      }
      s.outputs = {1, y};
      auto code = model->operator_codes()->Get(op->opcode_index());
      if (code->builtin_code() == BuiltinOperator_CUSTOM) {
        s.name = code->custom_code()->c_str() + 6;
      } else {
        auto p = op->builtin_options_as_Conv2DOptions();
        int filter = op->inputs()->Get(1), bias = op->inputs()->Get(2);
        auto scale = [&](int i) { return graph->tensors()->Get(i)->quantization()->scale()->data(); };
        int ci = shapes[x].dims[3], co = shapes[y].dims[3], kw = shapes[filter].dims[2];
        int pad = p->padding() == Padding_SAME ? (kw - 1) * p->dilation_w_factor() / 2 : 0;
        // Only reuse a packed pointwise op when all its data and
        // quantization parameters agree. All calls are sequential.
        if (kw == 1)
          for (const auto& prior : steps) {
            if (!prior->conv || !prior->owner) continue;
            auto f = prior->inputs[2], b = prior->inputs[3];
            if (ts[f].data.raw == ts[filter].data.raw && ts[b].data.raw == ts[bias].data.raw &&
                shapes[f].dims[3] == ci && shapes[f].dims[0] == co && *scale(prior->inputs[1]) == *scale(x) &&
                *scale(prior->outputs[1]) == *scale(y) &&
                !memcmp(scale(f), scale(filter), co * sizeof(float))) {
              s.conv = prior->conv;
              s.owner = false;
              break;
            }
          }
        if (!s.conv && xnn_create_convolution2d_nhwc_qs8_qc8w(
                           0, pad, 0, pad, 1, kw, 1, p->stride_w(), 1, p->dilation_w_factor(), 1, ci, co, ci,
                           co, 0, *scale(x), scale(filter), ts[filter].data.int8, ts[bias].data.i32, 0,
                           *scale(y), -128, 127, 0, nullptr, &s.conv) != xnn_status_success)
          return false;
      }
    }
    for (int i : *graph->outputs()) last[i] = -1;
    for (size_t i = 0; i < count; i++)
      if (last[i] >= 0) steps[last[i]]->release.push_back(i);
    return true;
  }
  bool run(size_t first, size_t end) {
    if (!first) executed = 0;
    for (size_t j = first; j < end; j++) {
      Step& s = *steps[j];
      int x = s.inputs[1], y = s.outputs[1], n = shapes[x].dims[2];
      if (s.conv) {
        size_t ws = 0, h = 0, t = 0;
        if (xnn_reshape_convolution2d_nhwc_qs8_qc8w(s.conv, 1, 1, n, &ws, &h, &t, nullptr) !=
            xnn_status_success)
          return false;
        allocate(y, t, shapes[y].dims[3]);
        scratch.resize(ws + 64);
        void* workspace = (void*)((uintptr_t(scratch.data()) + 63) & ~uintptr_t(63));
        if (xnn_setup_convolution2d_nhwc_qs8_qc8w(s.conv, workspace, ts[x].data.int8, ts[y].data.int8) !=
                xnn_status_success ||
            xnn_run_operator(s.conv, nullptr) != xnn_status_success)
          return false;
        executed++;
      } else {
        TfLiteNode node{};
        node.inputs = reinterpret_cast<TfLiteIntArray*>(s.inputs.data());
        node.outputs = reinterpret_cast<TfLiteIntArray*>(s.outputs.data());
        auto p = (const I*)s.op->custom_options()->data();
        node.custom_initial_data = p;
        allocate(y, n * p[0] + p[1], p[2]);
        if (Kernel(&ctx, &node, s.name).run() != kTfLiteOk) return false;
      }
      for (int id : s.release) freeBuffers.emplace_back().swap(data[id]);
    }
    return true;
  }
};
Graph enc, dec;
int length = 0;
}  // namespace
extern "C" {
EMSCRIPTEN_KEEPALIVE int init_model(const uint8_t* bytes, int size) {
  flatbuffers::Verifier verifier(bytes, size);
  if (!VerifyModelBuffer(verifier) || xnn_initialize(nullptr) != xnn_status_success) return 0;
  auto model = GetModel(bytes);
  return enc.open(model, 0) && dec.open(model, 1);
}
EMSCRIPTEN_KEEPALIVE int encode(const I* ids, int n, const Q* style) {
  if (n < 3 || n > 153) return 0;
  enc.set(0, n, 1, ids);
  enc.set(1, 1, 128, style + 128);
  if (!enc.run(0, enc.steps.size())) return 0;
  auto dur = enc.output(0).data.i32;
  length = 0;
  for (int i = 0; i < n; i++) length += dur[i];
  if (length < n || length > n * 48) return 0;
  for (int j = 0; j < 2; j++) {
    int width = j ? 384 : 256;
    dec.set(j, length, width, nullptr);
    auto from = enc.output(1 + j).data.int8, to = dec.input(j).data.int8;
    for (int i = 0; i < n; i++)
      for (int t = 0; t < dur[i]; t++) {
        memcpy(to, from + i * width, width);
        to += width;
      }
    dec.set(2 + j, 1, 128, style + 128 * j);
  }
  return length;
}
EMSCRIPTEN_KEEPALIVE int decode(int step) {
  if (step < 0 || step >= 4) return 0;
  return dec.run(step * dec.steps.size() / 4, (step + 1) * dec.steps.size() / 4);
}
EMSCRIPTEN_KEEPALIVE const I* durations() { return enc.output(0).data.i32; }
EMSCRIPTEN_KEEPALIVE const Q* waveform() {
  return enc.executed + dec.executed == 221 && dec.output(0).bytes == size_t(length) * 600
             ? dec.output(0).data.int8
             : nullptr;
}
}
