// xnnrt public types.
#pragma once

#include <cstddef>
#include <cstdint>

namespace xnnrt {

// Element types. Values are those of TfLiteType (TFLite 2.20), so a value can be passed to code
// written for TfLiteType with a cast.
enum class DataType : int {
  NoType = 0,
  Float32 = 1,
  Int32 = 2,
  UInt8 = 3,
  Int64 = 4,
  Bool = 6,
  Int16 = 7,
  Int8 = 9,
  Float16 = 10,
};

// Per-tensor ("legacy") quantization parameters, as TfLiteTensor::params: real = scale * (q - zp).
// For per-channel quantized tensors scale = 0 and zero_point = 0 (as in TFLite).
struct QuantParams {
  float scale = 0.0f;
  int32_t zero_point = 0;
};

enum class Status : int {
  Ok = 0,
  Error = 1,
};

// Why Interpreter::create() failed, by the TensorFlow Lite stage that rejects the same model
// (segmentation.cpp maps these to the load return codes -1/-2/-3 of the former TFLite code).
enum class CreateError : int {
  None = 0,
  // The buffer is not a valid .tflite flatbuffer: size, "TFL3" identifier, flatbuffers::Verifier
  // (tflite::FlatBufferModel::BuildFromBuffer returned null).
  InvalidModel = 1,
  // The model is a valid flatbuffer that xnnrt does not accept: schema version, subgraphs, tensor
  // types/quantization/buffers, unsupported operators or options (InterpreterBuilder failed).
  Unsupported = 2,
  // Delegation to XNNPACK, xnnrt kernel selection/preparation or tensor allocation failed
  // (ModifyGraphWithDelegate / AllocateTensors).
  Prepare = 3,
};

}  // namespace xnnrt
