// Specialised executor for the converted model. Convolutions run on an XNNPACK
// microkernel, the other operators on the kernels shared with TFLite. Weights
// stay in memory as bytes. A plan per sentence length places all activations
// in one arena and lets operators overwrite an input that nobody reads again.
#include <emscripten.h>

#include <array>
#include <map>
#include <string>

#include "conv.h"
#include "kernels.h"
#include "unpack.h"

// The hot loops are in the headers above. Compile everything else for size.
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#include "load.h"
#include "memory.h"
#include "model.h"

namespace {
using namespace kitten;
struct Shape {
  int size;
  int dims[4];
  size_t count() const {
    size_t n = 1;
    for (int i = 0; i < size; i++) n *= dims[i];
    return n;
  }
};
// Integer weights of a custom operator, in row order.
struct Rows {
  const int8_t* codes;
  const float* scale;
  int scales, rows, width;
  void expand(float* out) const {
    for (int k = 0; k < rows; k++)
      for (int j = 0; j < width; j++) *out++ = scale[k % scales] * codes[size_t(k) * width + j];
  }
};
struct Step {
  std::string name;  // empty for a plain convolution
  vector<I> params;
  const Conv* conv = nullptr;
  int source;          // what a convolution reads
  vector<int> inputs;  // count, then ids: the layout of TfLiteIntArray
  std::array<int, 2> outputs{};
  int block = -1;  // temporary storage
  bool upsample() const { return conv && !name.empty(); }
};
struct Graph {
  static constexpr int kFrames = 40;  // of an upsampling layer at a time
  vector<TfLiteTensor> ts;
  vector<Shape> shapes;
  vector<Step> steps;
  vector<int> inputs, outputs, last, where;
  vector<Block> blocks;
  std::map<int, Rows> rows;
  std::map<std::array<int, 4>, Conv> convs;
  TfLiteContext ctx{};
  int executed = 0;
  bool keep = false;  // every tensor stays readable, for the tests
  TfLiteTensor& input(int i) { return ts[inputs[i]]; }
  TfLiteTensor& output(int i) { return ts[outputs[i]]; }

  static const Tensor* tensor(const SubGraph* g, int i) { return g->tensors()->Get(i); }
  static bool unpacks(const Model* model, const Operator* op) {
    auto code = model->operator_codes()->Get(op->opcode_index());
    return code->builtin_code() == BuiltinOperator_CUSTOM && code->custom_code()->str() == "KittenUnpack";
  }
  // Everything read from the model here is copied, except the constants. Those
  // are registered with the loader.
  bool open(const Model* model, int index, Loader& loader) {
    auto graph = model->subgraphs()->Get(index);
    const size_t count = graph->tensors()->size();
    ts.resize(count);
    shapes.resize(count);
    where.resize(count);
    last.assign(count, -1);
    ctx.tensors = ts.data();
    inputs.assign(graph->inputs()->begin(), graph->inputs()->end());
    outputs.assign(graph->outputs()->begin(), graph->outputs()->end());
    for (size_t j = 0; j < count; j++) {
      auto shape = tensor(graph, j)->shape();
      ts[j].dims = reinterpret_cast<TfLiteIntArray*>(&shapes[j]);
      shapes[j].size = shape->size();
      if (shapes[j].size > 4) return false;
      std::copy(shape->begin(), shape->end(), shapes[j].dims);
    }
    auto stored = [&](int id) -> const uint8_t* {
      auto t = tensor(graph, id);
      auto v = t->buffer() < model->buffers()->size() ? model->buffers()->Get(t->buffer())->data() : nullptr;
      const size_t item = t->type() == TensorType_FLOAT32 ? 4 : 1;
      return v && v->size() == shapes[id].count() * item ? v->data() : nullptr;
    };
    std::map<int, const Operator*> packed;  // tensors written by KittenUnpack
    // In row order, or in the panels of Conv.
    auto unpack = [&](int id, int panel, const int8_t** codes, const float** scale, int& scales) {
      auto in = packed[id]->inputs();
      if (in->size() != 3 || shapes[in->Get(2)].size != 1 || !stored(in->Get(0)) || !stored(in->Get(2)))
        return false;
      if (!loader.tables.open(stored(in->Get(1)), shapes[in->Get(1)].count())) return false;
      const int channels = shapes[id].dims[0];
      scales = shapes[in->Get(2)].count();
      if (channels < 1 || scales < 1 || channels % scales) return false;
      loader.floats(scale, stored(in->Get(2)), scales);
      loader.codes(codes, stored(in->Get(0)), shapes[in->Get(0)].count(), channels,
                   shapes[id].count() / channels, panel);
      return true;
    };
    for (const auto op : *graph->operators()) {
      auto code = model->operator_codes()->Get(op->opcode_index());
      const int x = op->inputs()->Get(0), y = op->outputs()->Get(0);
      if (unpacks(model, op)) {
        packed[y] = op;
        continue;
      }
      if (code->builtin_code() == BuiltinOperator_CONV_2D) {
        auto o = op->builtin_options_as_Conv2DOptions();
        const int filter = op->inputs()->Get(1), bias = op->inputs()->Get(2);
        // The transformer applies the same layers twelve times. Store them once.
        auto [at, created] = convs.try_emplace({filter, bias, o->stride_w(), o->dilation_w_factor()});
        Conv& c = at->second;
        if (created) {
          const int kernel = shapes[filter].dims[2], dilation = o->dilation_w_factor();
          c = {shapes[x].dims[3], shapes[y].dims[3], kernel, o->stride_w(), dilation};
          c.pad = o->padding() == Padding_SAME ? (kernel - 1) * dilation / 2 : 0;
          if (!stored(bias) || shapes[bias].count() != size_t(c.out) ||
              shapes[filter].count() != size_t(c.out) * c.width() ||
              (!packed.count(filter) && !stored(filter)))
            return false;
          loader.floats(&c.bias, stored(bias), c.out);
          if (!packed.count(filter))
            loader.floats(&c.weights, stored(filter), c.out, c.width(), Conv::kPanel);
          else if (!unpack(filter, Conv::kPanel, &c.codes, &c.scale, c.scales))
            return false;
        }
        Step& s = steps.emplace_back();
        s.conv = &c;
        s.source = x;
        s.outputs = {1, y};
        last[x] = steps.size() - 1;
        continue;
      }
      const char* name = code->custom_code()->c_str() + 6;
      // Upsampling: the convolution before it runs piece by piece in the same step.
      const bool joined = !strcmp(name, "Overlap") && !steps.empty() && steps.back().outputs[1] == x;
      Step& s = joined ? steps.back() : steps.emplace_back();
      s.name = name;
      s.outputs = {1, y};
      s.params.resize(op->custom_options()->size() / 4);
      memcpy(s.params.data(), op->custom_options()->data(), s.params.size() * 4);
      s.inputs.push_back(op->inputs()->size());
      for (int i : *op->inputs()) {
        s.inputs.push_back(i);
        if (stored(i)) {
          loader.floats(const_cast<const float**>(&ts[i].data.f), stored(i), shapes[i].count());
        } else if (packed.count(i)) {
          auto [at, created] = rows.try_emplace(i);
          Rows& r = at->second;
          if (created && !unpack(i, 1, &r.codes, &r.scale, r.scales)) return false;
          r.rows = shapes[i].dims[0];
          r.width = shapes[i].count() / r.rows;
        } else {
          last[i] = steps.size() - 1;
        }
      }
    }
    return true;
  }

  bool inplace(const Step& s) const {
    if (s.conv) return !s.upsample() && s.conv->inplace();
    for (auto name : {"Adaptive", "Add", "Norm", "StyleNorm", "Gelu", "Leaky"})
      if (s.name == name) return true;
    return false;
  }

  // Shapes and offsets for n rows of input. Returns the size of the arena.
  size_t plan(int n) {
    const int end = steps.size();
    blocks.clear();
    auto add = [&](size_t bytes, int from, int to) {
      blocks.push_back({aligned(bytes + kAlign), from, keep ? end : to, 0});
      return int(blocks.size()) - 1;
    };
    auto shape = [&](int id, int rows, int cols) {
      shapes[id] = {4, {1, 1, rows, cols}};
      ts[id].bytes = size_t(rows) * cols * 4;
    };
    for (int i : outputs) last[i] = end;
    std::fill(where.begin(), where.end(), -1);
    for (int i : inputs) {
      shape(i, shapes[i].dims[2] == 1 ? 1 : n, shapes[i].dims[3]);
      where[i] = add(ts[i].bytes, 0, last[i]);
    }
    for (int j = 0; j < end; j++) {
      Step& s = steps[j];
      const int y = s.outputs[1];
      size_t temporary = 0;
      int from = s.conv ? s.source : s.inputs[1], t = shapes[from].dims[2];
      if (s.conv) {
        t = s.conv->rows(t);
        temporary = s.conv->scratch();
        if (s.upsample()) {
          shape(s.inputs[1], t, s.conv->out);
          temporary += size_t(kFrames + 1) * s.conv->out;
        }
      }
      if (!s.name.empty()) t = t * s.params[0] + s.params[1];
      shape(y, t, s.conv && !s.upsample() ? s.conv->out : s.params[2]);
      for (int i = 1; i < int(s.inputs.size()); i++)
        if (rows.count(s.inputs[i])) temporary += shapes[s.inputs[i]].count();
      s.block = temporary ? add(temporary * 4, j, j) : -1;
      if (inplace(s) && !keep) {
        const int candidates = s.name == "Add" ? 2 : 1;
        for (int i = 0; i < candidates && where[y] < 0; i++) {
          const int x = s.conv ? s.source : s.inputs[1 + i];
          if (last[x] == j && where[x] >= 0 && ts[x].bytes == ts[y].bytes) where[y] = where[x];
        }
      }
      if (where[y] < 0)
        where[y] = add(ts[y].bytes, j, last[y]);
      else
        blocks[where[y]].last = last[y];
    }
    return place(blocks);
  }
  void bind(char* arena) {
    for (size_t i = 0; i < where.size(); i++)
      if (where[i] >= 0) ts[i].data.raw = arena + blocks[where[i]].offset;
    memory = arena;
  }
  char* memory;

  bool run(size_t first, size_t end) {
    if (!first) executed = 0;
    for (size_t j = first; j < end; j++)
      if (!step(steps[j])) return false;
    return true;
  }
  bool step(Step& s) {
    auto temp = s.block < 0 ? nullptr : reinterpret_cast<float*>(memory + blocks[s.block].offset);
    float* y = ts[s.outputs[1]].data.f;
    executed += s.conv != nullptr;
    if (s.name.empty()) {
      s.conv->run(ts[s.source].data.f, shapes[s.source].dims[2], y, temp);
      return true;
    }
    for (size_t i = 1; i < s.inputs.size(); i++)
      if (auto r = rows.find(s.inputs[i]); r != rows.end()) {
        r->second.expand(temp);
        ts[r->first].data.f = temp;
        temp += shapes[r->first].count();
      }
    TfLiteNode node{};
    node.inputs = reinterpret_cast<TfLiteIntArray*>(s.inputs.data());
    node.outputs = reinterpret_cast<TfLiteIntArray*>(s.outputs.data());
    node.custom_initial_data = s.params.data();
    Kernel kernel(&ctx, &node, s.name.c_str());
    if (!s.conv) return kernel.run() == kTfLiteOk;
    // A few input rows at a time, after the last row of the previous piece.
    const Conv& c = *s.conv;
    const float* x = ts[s.source].data.f;
    float* piece = temp + c.scratch();
    for (int t = 0; t <= kernel.n; t += kFrames) {
      const int now = std::min(kFrames, kernel.n - t);
      if (now > 0) c.run(x + size_t(t) * c.in, now, piece + c.out, temp);
      kernel.overlap(piece, t - 1, t, std::min(t + kFrames, kernel.n + 1));
      memcpy(piece, piece + size_t(kFrames) * c.out, c.out * 4);
    }
    return true;
  }
};
Region region;
Graph enc, dec;
int length = 0;
I counts[153];
}  // namespace
extern "C" {
// Where to put the model file. Its bytes become working memory after init_model.
EMSCRIPTEN_KEEPALIVE uint8_t* model_buffer(int size) {
  return !region.arena && size > 0 && region.reserve(size) ? reinterpret_cast<uint8_t*>(region.arena)
                                                           : nullptr;
}
EMSCRIPTEN_KEEPALIVE int init_model(const uint8_t* bytes, int size) {
  if (!enc.steps.empty() || size < 0 || !Verifier(bytes, size).model()) return 0;
  auto model = GetModel(bytes);
  Loader loader;
  return model->subgraphs()->size() == 2 && enc.open(model, 0, loader) && dec.open(model, 1, loader) &&
         loader.run(region);
}
// style holds 256 floats: the decoder half, then the prosody half.
EMSCRIPTEN_KEEPALIVE int encode(const I* ids, int n, const float* style) {
  if (n < 3 || n > 153) return 0;
  const size_t used = enc.plan(n);
  if (!region.reserve(used)) return 0;
  enc.bind(region.arena);
  memcpy(enc.input(0).data.raw, ids, n * 4);
  memcpy(enc.input(1).data.raw, style + 128, 512);
  if (!enc.run(0, enc.steps.size())) return 0;
  memcpy(counts, enc.output(0).data.i32, n * 4);
  length = 0;
  for (int i = 0; i < n; i++) length += counts[i];
  if (length < n || length > n * 50) return 0;
  // The decoder takes over the arena. Repeat its inputs from a copy.
  vector<float> kept[2];
  for (int j = 0; j < 2; j++) {
    auto& t = enc.output(1 + j);
    kept[j].assign(t.data.f, t.data.f + t.bytes / 4);
  }
  const size_t above = enc.keep ? used : 0;
  if (!region.reserve(above + dec.plan(length))) return 0;
  dec.bind(region.arena + above);
  for (int j = 0; j < 2; j++) {
    const int width = j ? 384 : 256;
    float* to = dec.input(j).data.f;
    for (int i = 0; i < n; i++)
      for (int t = 0; t < counts[i]; t++, to += width) memcpy(to, &kept[j][i * width], width * 4);
    memcpy(dec.input(2 + j).data.raw, style + 128 * j, 512);
  }
  return length;
}
EMSCRIPTEN_KEEPALIVE int decode(int step) {
  if (step < 0 || step >= 4) return 0;
  return dec.run(step * dec.steps.size() / 4, (step + 1) * dec.steps.size() / 4);
}
EMSCRIPTEN_KEEPALIVE const I* durations() { return counts; }
EMSCRIPTEN_KEEPALIVE const float* waveform() {
  return enc.executed + dec.executed == 221 && dec.output(0).bytes == size_t(length) * 600 * 4
             ? dec.output(0).data.f
             : nullptr;
}
}
#pragma clang attribute pop
