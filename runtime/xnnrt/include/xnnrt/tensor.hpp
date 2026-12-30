// xnnrt public tensor view.
#pragma once

#include <cstddef>
#include <cstdint>

#include "xnnrt/types.hpp"

namespace xnnrt {

namespace tfl {
struct TfLiteTensor;
}

// Read/write view of a tensor owned by an Interpreter. Valid as long as the Interpreter lives.
// Shapes are final after Interpreter::create() (static-shape models); for tensors whose shape
// depends on data (computed by RESHAPE with a dynamic shape tensor, for instance) the shape is
// updated by invoke().
class Tensor {
 public:
  DataType type() const;
  const char* name() const;
  int numDims() const;
  int dim(int i) const;
  const int* dims() const;  // numDims() values
  size_t numElements() const;
  size_t bytes() const;
  QuantParams params() const;  // per-tensor quantization (TfLiteTensor::params)

  void* data();
  const void* data() const;
  // Typed access; returns nullptr if T does not match type().
  template <typename T>
  T* data();
  template <typename T>
  const T* data() const;

  explicit Tensor(tfl::TfLiteTensor* t) : t_(t) {}

 private:
  bool typeIs(DataType expected) const;
  tfl::TfLiteTensor* t_;
};

namespace detail {
template <typename T>
struct TypeOf;
template <>
struct TypeOf<float> {
  static constexpr DataType value = DataType::Float32;
};
template <>
struct TypeOf<int32_t> {
  static constexpr DataType value = DataType::Int32;
};
template <>
struct TypeOf<uint8_t> {
  static constexpr DataType value = DataType::UInt8;
};
template <>
struct TypeOf<int64_t> {
  static constexpr DataType value = DataType::Int64;
};
template <>
struct TypeOf<int16_t> {
  static constexpr DataType value = DataType::Int16;
};
template <>
struct TypeOf<int8_t> {
  static constexpr DataType value = DataType::Int8;
};
template <>
struct TypeOf<bool> {
  static constexpr DataType value = DataType::Bool;
};
}  // namespace detail

template <typename T>
T* Tensor::data() {
  return typeIs(detail::TypeOf<T>::value) ? static_cast<T*>(data()) : nullptr;
}
template <typename T>
const T* Tensor::data() const {
  return typeIs(detail::TypeOf<T>::value) ? static_cast<const T*>(data()) : nullptr;
}

}  // namespace xnnrt
