// Reference runner for locally generated, trusted Kitten flatbuffers only.
// Reads PREFIX.in from conversion/reference.py and writes PREFIX.out with the
// int32 durations and the float waveform. tests/parity.mjs --native checks them.
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "kernels.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model_builder.h"
#include "unpack.h"

using namespace kitten;
using std::string;
using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
static void check(bool b, const string& what) {
  if (!b) {
    std::cerr << "Failed: " << what << '\n';
    exit(1);
  }
}
static const char* opname(TfLiteNode* n) { return static_cast<const char*>(n->user_data); }

static void install(tflite::MutableOpResolver& ops) {
#define OP(NAME)                                                                                    \
  {                                                                                                 \
    TfLiteRegistration r{};                                                                         \
    r.init = [](TfLiteContext*, const char*, size_t) -> void* { return const_cast<char*>(#NAME); }; \
    r.prepare = [](TfLiteContext* c, TfLiteNode* n) { return Kernel(c, n, opname(n)).prepare(); };  \
    r.invoke = [](TfLiteContext* c, TfLiteNode* n) { return Kernel(c, n, opname(n)).run(); };       \
    ops.AddCustom("Kitten" #NAME, &r);                                                              \
  }
  OP(Embed)
  OP(Norm)
  OP(StyleNorm)
  OP(Adaptive)
  OP(LSTM)
  OP(Attention)
  OP(Leaky) OP(Gelu) OP(Add) OP(Concat) OP(Duration) OP(Double) OP(Repeat) OP(Pad) OP(Source) OP(Polar)
      OP(Overlap) OP(Inverse)
#undef OP
}

static TfLiteTensor* input(tflite::Subgraph* g, int i) { return g->tensor(g->inputs()[i]); }
static TfLiteTensor* output(tflite::Subgraph* g, int i) { return g->tensor(g->outputs()[i]); }

// TFLite and its delegate want constant filters. Replace every KittenUnpack
// node with the weights it stands for.
static std::string expand(const tflite::Model* source) {
  std::unique_ptr<tflite::ModelT> model(source->UnPack());
  for (auto& g : model->subgraphs) {
    std::vector<std::unique_ptr<tflite::OperatorT>> rest;
    auto bytes = [&](int id) -> std::vector<uint8_t>& {
      return model->buffers[g->tensors[id]->buffer]->data;
    };
    for (auto& op : g->operators) {
      if (model->operator_codes[op->opcode_index]->custom_code != "KittenUnpack") {
        rest.push_back(std::move(op));
        continue;
      }
      auto& y = g->tensors[op->outputs[0]];
      size_t size = 1;
      for (int d : y->shape) size *= d;
      auto &stream = bytes(op->inputs[0]), &tables = bytes(op->inputs[1]), &scale = bytes(op->inputs[2]);
      std::vector<float> weights(size);
      const int rows = y->shape[0], width = size / rows, scales = scale.size() / 4;
      auto factor = reinterpret_cast<const float*>(scale.data());
      std::vector<int8_t> line(width);
      Unpacker unpacker;
      check(scales > 0 && unpacker.open(tables.data(), tables.size()) &&
                unpacker.decode(
                    stream.data(), stream.size(), rows, width, [&](int) { return line.data(); },
                    [&](int k) {
                      for (int i = 0; i < width; i++)
                        weights[size_t(k) * width + i] = factor[k % scales] * line[i];
                    }),
            "weights");
      auto buffer = std::make_unique<tflite::BufferT>();
      buffer->data.assign(reinterpret_cast<uint8_t*>(weights.data()),
                          reinterpret_cast<uint8_t*>(weights.data() + size));
      y->buffer = model->buffers.size();
      model->buffers.push_back(std::move(buffer));
    }
    g->operators = std::move(rest);
  }
  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(tflite::Model::Pack(builder, model.get()), tflite::ModelIdentifier());
  return {reinterpret_cast<const char*>(builder.GetBufferPointer()), builder.GetSize()};
}

static int plan(tflite::Subgraph* g, TfLiteDelegate* delegate) {
  int nodes = 0, partitions = 0, custom = 0;
  for (int id : g->execution_plan()) {
    auto& pair = *g->node_and_registration(id);
    if (pair.first.delegate == delegate) {
      auto* p = static_cast<const TfLiteDelegateParams*>(pair.first.builtin_data);
      nodes += p->nodes_to_replace->size;
      partitions++;
    } else {
      check(pair.second.custom_name != nullptr, "nondelegated builtin " + std::to_string(id));
      custom++;
    }
  }
  std::cerr << g->GetName() << " XNNPACK nodes=" << nodes << " partitions=" << partitions
            << " custom=" << custom << "\n";
  return nodes;
}

int main(int argc, char** argv) {
  check(argc >= 5, "kitten model.tflite threads repetitions sample-prefix ...");
  auto start = Clock::now();
  auto packed = tflite::FlatBufferModel::VerifyAndBuildFromFile(argv[1]);
  check(bool(packed), "model");
  const auto expanded = expand(packed->GetModel());
  auto model = tflite::FlatBufferModel::BuildFromBuffer(expanded.data(), expanded.size());
  check(bool(model), "expanded model");
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates ops;
  install(ops);
  auto opt = TfLiteXNNPackDelegateOptionsDefault();
  opt.num_threads = std::stoi(argv[2]);
  opt.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_SUBGRAPH_RESHAPING;
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)> xnn(
      TfLiteXNNPackDelegateCreate(&opt), TfLiteXNNPackDelegateDelete);
  check(bool(xnn), "XNNPACK");
  std::unique_ptr<tflite::Interpreter> rt;
  check(tflite::InterpreterBuilder(*model, ops)(&rt) == kTfLiteOk && rt->subgraphs_size() == 2,
        "interpreter");
  auto enc = rt->subgraph(0), dec = rt->subgraph(1);
  check(rt->ModifyGraphWithDelegate(xnn.get()) == kTfLiteOk, "delegate");
  check(plan(enc, xnn.get()) + plan(dec, xnn.get()) == 221, "expected 221 delegated convolutions");
  std::cerr << "load_ms=" << ms(start) << "\n";
  for (int ix = 4; ix < argc; ix++) {
    string path = argv[ix];
    std::ifstream f(path + ".in", std::ios::binary);
    int n = 0;
    f.read((char*)&n, 4);
    check(n > 2 && n <= 153, "token count");
    vector<I> ids(n);
    float style[256];
    f.read((char*)ids.data(), n * 4);
    f.read((char*)style, sizeof style);
    check(bool(f), "inputs");
    for (int iter = 0; iter < std::stoi(argv[3]); iter++) {
      auto begin = Clock::now();
      if (input(enc, 0)->dims->data[2] != n || ix == 4 && !iter) {
        check(enc->ResizeInputTensor(enc->inputs()[0], {1, 1, n, 1}) == kTfLiteOk, "resize encoder");
        check(enc->AllocateTensors() == kTfLiteOk, "allocate encoder");
      }
      memcpy(input(enc, 0)->data.i32, ids.data(), n * 4);
      memcpy(input(enc, 1)->data.f, style + 128, 512);
      check(enc->Invoke() == kTfLiteOk, "encode");
      auto dur = output(enc, 0)->data.i32;
      int frames = 0;
      for (int i = 0; i < n; ++i) frames += dur[i];
      check(frames >= n && frames <= n * 50, "duration");
      double encoder_ms = ms(begin);
      if (input(dec, 0)->dims->data[2] != frames || ix == 4 && !iter) {
        for (int i = 0; i < 2; ++i)
          check(dec->ResizeInputTensor(dec->inputs()[i], {1, 1, frames, i ? 384 : 256}) == kTfLiteOk,
                "resize decoder");
        check(dec->AllocateTensors() == kTfLiteOk, "allocate decoder");
      }
      for (int j = 0; j < 2; j++) {
        int width = j ? 384 : 256;
        auto from = output(enc, 1 + j)->data.f, to = input(dec, j)->data.f;
        for (int i = 0; i < n; i++)
          for (int t = 0; t < dur[i]; t++) {
            memcpy(to, from + i * width, width * 4);
            to += width;
          }
        memcpy(input(dec, 2 + j)->data.f, style + 128 * j, 512);
      }
      check(dec->Invoke() == kTfLiteOk, "decode");
      double elapsed = ms(begin);
      auto y = output(dec, 0);
      check(y->bytes == size_t(frames) * 600 * 4, "length");
      std::cout << path << " " << iter << " " << frames << " " << encoder_ms << " " << elapsed << std::endl;
      if (iter == 0) {
        std::ofstream out(path + ".out", std::ios::binary);
        out.write((char*)dur, n * 4);
        out.write(y->data.raw, y->bytes);
        check(bool(out), "write");
      }
    }
  }
}
