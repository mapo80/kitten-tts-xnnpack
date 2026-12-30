// The part of the TFLite file format that the executor reads.
//
// Accessors follow the names of the generated schema. They do not check
// anything: call verify() once on the whole file first.
#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <string>
#include <type_traits>

namespace kitten {
template <class T>
inline T peek(const void* p) {
  T v;
  memcpy(&v, p, sizeof v);
  return v;
}

struct Table {
  // Address of a field, or null when it is absent. Slots count from 4 in steps of 2.
  const uint8_t* field(int slot) const {
    auto p = reinterpret_cast<const uint8_t*>(this);
    auto layout = p - peek<int32_t>(p);
    const int at = slot < peek<uint16_t>(layout) ? peek<uint16_t>(layout + slot) : 0;
    return at ? p + at : nullptr;
  }
  template <class T>
  T value(int slot, T absent = 0) const {
    auto p = field(slot);
    return p ? peek<T>(p) : absent;
  }
  template <class T>
  const T* child(int slot) const {
    auto p = field(slot);
    return p ? reinterpret_cast<const T*>(p + peek<uint32_t>(p)) : nullptr;
  }
};

// Elements are numbers, or offsets to tables when T is a table.
template <class T>
struct Vector {
  static constexpr bool kTables = std::is_base_of_v<Table, T>;
  using Item = std::conditional_t<kTables, const T*, T>;
  static constexpr size_t kSize = kTables ? 4 : sizeof(T);
  uint32_t size() const { return peek<uint32_t>(this); }
  const uint8_t* data() const { return reinterpret_cast<const uint8_t*>(this) + 4; }
  const char* c_str() const { return reinterpret_cast<const char*>(data()); }
  std::string str() const { return {c_str(), size()}; }
  Item Get(uint32_t i) const {
    auto p = data() + i * kSize;
    if constexpr (kTables)
      return reinterpret_cast<const T*>(p + peek<uint32_t>(p));
    else
      return peek<T>(p);
  }
  struct Iterator {
    using iterator_category = std::input_iterator_tag;
    using value_type = Item;
    using difference_type = std::ptrdiff_t;
    using pointer = const Item*;
    using reference = Item;
    const Vector* v;
    uint32_t i;
    Item operator*() const { return v->Get(i); }
    Iterator& operator++() { return ++i, *this; }
    Iterator operator++(int) { return {v, i++}; }
    bool operator==(const Iterator& o) const { return i == o.i; }
    bool operator!=(const Iterator& o) const { return i != o.i; }
  };
  Iterator begin() const { return {this, 0}; }
  Iterator end() const { return {this, size()}; }
};
using Numbers = Vector<int32_t>;
using Bytes = Vector<uint8_t>;

enum { TensorType_FLOAT32 = 0, TensorType_INT32 = 2, TensorType_UINT8 = 3 };
enum { BuiltinOperator_CONV_2D = 3, BuiltinOperator_CUSTOM = 32 };
enum { Padding_SAME = 0 };

struct Buffer : Table {
  const Bytes* data() const { return child<Bytes>(4); }
};
struct Tensor : Table {
  const Numbers* shape() const { return child<Numbers>(4); }
  int type() const { return value<int8_t>(6); }
  uint32_t buffer() const { return value<uint32_t>(8); }
  const Bytes* name() const { return child<Bytes>(10); }
};
struct Conv2DOptions : Table {
  int padding() const { return value<int8_t>(4); }
  int stride_w() const { return value<int32_t>(6); }
  int dilation_w_factor() const { return value<int32_t>(12, 1); }
};
struct Operator : Table {
  uint32_t opcode_index() const { return value<uint32_t>(4); }
  const Numbers* inputs() const { return child<Numbers>(6); }
  const Numbers* outputs() const { return child<Numbers>(8); }
  const Conv2DOptions* builtin_options_as_Conv2DOptions() const { return child<Conv2DOptions>(12); }
  const Bytes* custom_options() const { return child<Bytes>(14); }
};
struct OperatorCode : Table {
  const Bytes* custom_code() const { return child<Bytes>(6); }
  int builtin_code() const { return value<int32_t>(10); }
};
struct SubGraph : Table {
  const Vector<Tensor>* tensors() const { return child<Vector<Tensor>>(4); }
  const Numbers* inputs() const { return child<Numbers>(6); }
  const Numbers* outputs() const { return child<Numbers>(8); }
  const Vector<Operator>* operators() const { return child<Vector<Operator>>(10); }
};
struct Model : Table {
  const Vector<OperatorCode>* operator_codes() const { return child<Vector<OperatorCode>>(6); }
  const Vector<SubGraph>* subgraphs() const { return child<Vector<SubGraph>>(8); }
  const Vector<Buffer>* buffers() const { return child<Vector<Buffer>>(12); }
};
inline const Model* GetModel(const void* p) {
  return reinterpret_cast<const Model*>(static_cast<const char*>(p) + peek<uint32_t>(p));
}

// Every byte that the accessors above can touch lies in the file, every index
// is valid and constants have the size of their shape.
class Verifier {
  const uint8_t* start;
  size_t size;

  bool inside(const void* p, uint64_t bytes) const {
    const uint64_t at = uintptr_t(p) - uintptr_t(start);
    return uintptr_t(p) >= uintptr_t(start) && at <= size && bytes <= size - at;
  }
  // slots: pairs of slot and width of the fields in use.
  bool table(const Table* t, std::initializer_list<std::array<int, 2>> slots) const {
    if (!t || !inside(t, 4)) return false;
    auto p = reinterpret_cast<const uint8_t*>(t);
    const int64_t at = (p - start) - int64_t(peek<int32_t>(p));
    if (at < 0 || uint64_t(at) + 4 > size) return false;
    const uint8_t* layout = start + at;
    const int length = peek<uint16_t>(layout), body = peek<uint16_t>(layout + 2);
    if (length < 4 || length % 2 || !inside(layout, length) || !inside(p, body)) return false;
    for (auto [slot, width] : slots)
      if (slot + 2 <= length && peek<uint16_t>(layout + slot) + width > body) return false;
    return true;
  }
  template <class T>
  bool vector(const Vector<T>* v, bool required = true) const {
    if (!v) return !required;
    return inside(v, 4) && inside(v->data(), uint64_t(v->size()) * Vector<T>::kSize);
  }
  bool name(const Bytes* s) const {
    return vector(s) && inside(s->data(), uint64_t(s->size()) + 1) && !s->data()[s->size()];
  }
  static bool below(const Numbers* v, uint32_t limit) {
    for (int i : *v)
      if (i < 0 || uint32_t(i) >= limit) return false;
    return true;
  }
  bool tensor(const Model* m, const Tensor* t) const {
    if (!table(t, {{4, 4}, {6, 1}, {8, 4}, {10, 4}}) || !vector(t->shape()) || !vector(t->name(), false)) return false;
    if (t->buffer() >= m->buffers()->size() || t->shape()->size() > 4) return false;
    uint64_t count = 1;
    for (int d : *t->shape()) {
      if (d < 0) return false;
      count *= d;
      if (count > size) count = uint64_t(size) + 1;  // more than any constant can hold
    }
    auto data = m->buffers()->Get(t->buffer())->data();
    return !data || !data->size() || data->size() == count * (t->type() == TensorType_UINT8 ? 1 : 4);
  }

 public:
  Verifier(const uint8_t* p, size_t n) : start(p), size(n) {}
  bool model() const {
    if (size < 8 || !inside(GetModel(start), 4)) return false;
    auto m = GetModel(start);
    if (!table(m, {{6, 4}, {8, 4}, {12, 4}})) return false;
    if (!vector(m->operator_codes()) || !vector(m->subgraphs()) || !vector(m->buffers())) return false;
    for (auto b : *m->buffers())
      if (!table(b, {{4, 4}}) || !vector(b->data(), false)) return false;
    for (auto c : *m->operator_codes()) {
      if (!table(c, {{6, 4}, {10, 4}})) return false;
      const bool custom = c->builtin_code() == BuiltinOperator_CUSTOM;
      if (custom ? !name(c->custom_code()) || c->custom_code()->size() < 6 : c->builtin_code() != BuiltinOperator_CONV_2D)
        return false;
    }
    for (auto g : *m->subgraphs()) {
      if (!table(g, {{4, 4}, {6, 4}, {8, 4}, {10, 4}})) return false;
      if (!vector(g->tensors()) || !vector(g->inputs()) || !vector(g->outputs()) || !vector(g->operators())) return false;
      const uint32_t count = g->tensors()->size();
      if (!below(g->inputs(), count) || !below(g->outputs(), count)) return false;
      for (auto t : *g->tensors())
        if (!tensor(m, t)) return false;
      for (auto op : *g->operators()) {
        if (!table(op, {{4, 4}, {6, 4}, {8, 4}, {12, 4}, {14, 4}})) return false;
        if (op->opcode_index() >= m->operator_codes()->size() || !vector(op->inputs()) || !vector(op->outputs())) return false;
        if (!op->inputs()->size() || op->outputs()->size() != 1) return false;
        if (!below(op->inputs(), count) || !below(op->outputs(), count)) return false;
        if (m->operator_codes()->Get(op->opcode_index())->builtin_code() == BuiltinOperator_CUSTOM) {
          if (!vector(op->custom_options(), false)) return false;
          continue;
        }
        auto o = op->builtin_options_as_Conv2DOptions();
        if (op->inputs()->size() != 3 || !table(o, {{4, 1}, {6, 4}, {12, 4}})) return false;
        if (o->stride_w() < 1 || o->stride_w() > 64 || o->dilation_w_factor() < 1 || o->dilation_w_factor() > 64) return false;
      }
    }
    return true;
  }
};
}  // namespace kitten
