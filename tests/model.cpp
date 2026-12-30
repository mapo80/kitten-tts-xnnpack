// Damage the graph part of a model file at random. The reader must refuse the
// file or read it without leaving it. Build with -fsanitize=address,undefined.
//   c++ -std=c++20 -O1 -g -fsanitize=address,undefined tests/model.cpp -o build/model && build/model models/kitten-it.tflite
#include "../runtime/kitten/model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>
using namespace kitten;

// Read everything the executor reads. Collects the addresses of the tables.
static uint64_t walk(const uint8_t* file, std::vector<size_t>* seen) {
  uint64_t sum = 0;
  auto mark = [&](const void* p) {
    if (seen) seen->push_back(static_cast<const uint8_t*>(p) - file);
  };
  auto bytes = [&](const Bytes* v, bool all) {
    if (!v) return;
    mark(v);
    const uint32_t n = v->size();
    for (uint32_t i = 0; i < n; i += all ? 1 : 997) sum += v->Get(i);
    if (n) sum += v->Get(n - 1);
  };
  auto m = GetModel(file);
  mark(m);
  for (auto c : *m->operator_codes()) {
    mark(c);
    sum += c->builtin_code();
    if (c->builtin_code() == BuiltinOperator_CUSTOM) sum += strlen(c->custom_code()->c_str() + 6);
  }
  for (auto b : *m->buffers()) mark(b), bytes(b->data(), false);
  for (auto g : *m->subgraphs()) {
    mark(g);
    for (auto v : {g->inputs(), g->outputs()})
      for (int i : *v) mark(v), sum += g->tensors()->Get(i)->type();
    for (auto t : *g->tensors()) {
      mark(t), mark(t->shape());
      uint64_t n = 1;
      for (int d : *t->shape()) n *= d;
      auto data = m->buffers()->Get(t->buffer())->data();
      const int item = t->type() == TensorType_UINT8 ? 1 : 4;
      if (data && n) sum += data->data()[n * item - 1];
      bytes(t->name(), true);
    }
    for (auto op : *g->operators()) {
      mark(op), mark(op->inputs());
      for (auto v : {op->inputs(), op->outputs()})
        for (int i : *v) sum += g->tensors()->Get(i)->type();
      if (m->operator_codes()->Get(op->opcode_index())->builtin_code() == BuiltinOperator_CONV_2D) {
        auto o = op->builtin_options_as_Conv2DOptions();
        mark(o);
        sum += o->padding() + o->stride_w() + o->dilation_w_factor() + op->inputs()->Get(2);
      } else {
        bytes(op->custom_options(), true);
      }
    }
  }
  return sum;
}

int main(int argc, char** argv) {
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
  // An exact allocation, so that the sanitizer sees the first byte outside.
  const size_t size = raw.size();
  auto file = static_cast<uint8_t*>(malloc(size));
  memcpy(file, raw.data(), size);
  if (!Verifier(file, size).model()) return puts("the intact model was refused"), 1;
  std::vector<size_t> seen;
  walk(file, &seen);
  std::mt19937 rng(1);
  int refused = 0, accepted = 0;
  const int rounds = argc > 2 ? atoi(argv[2]) : 20000;
  for (int i = 0; i < rounds; i++) {
    size_t at[3];
    const int edits = 1 + rng() % 3;
    for (int k = 0; k < edits; k++) {
      // Near a table, its layout or one of its vectors.
      at[k] = std::min(size - 4, seen[rng() % seen.size()] + rng() % 24);
      uint32_t v = rng();
      const int kind = rng() % 4;
      if (kind == 1) v = rng() % 64;
      if (kind == 2) v = -int(rng() % 64);
      if (kind == 3) v = peek<uint32_t>(file + at[k]) ^ (1u << rng() % 32);
      memcpy(file + at[k], &v, 4);
    }
    if (Verifier(file, size).model())
      accepted++, walk(file, nullptr);
    else
      refused++;
    for (int k = 0; k < edits; k++) memcpy(file + at[k], raw.data() + at[k], 4);
  }
  int cut = 0;
  for (int i = 0; i < 300; i++) {  // truncated files
    const size_t n = rng() % size;
    auto part = static_cast<uint8_t*>(malloc(n + !n));
    memcpy(part, raw.data(), n);
    if (Verifier(part, n).model()) walk(part, nullptr);
    else cut++;
    free(part);
  }
  printf("%d damaged files refused, %d still valid, %d of 300 truncated files refused, no access outside the file\n", refused, accepted, cut);
  free(file);
}
