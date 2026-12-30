// Copyright 2017-2025 The TensorFlow Authors; modifications for xnnrt. Apache License 2.0.
//
// .tflite reader: flatbuffers::Verifier + the official TFLite 2.20.0 schema header
// (third_party/tflite/.../schema_generated.h), then the same tensor/node construction as
// tflite::InterpreterBuilder (tensorflow/lite/core/interpreter_builder.cc) and the same builtin
// option parsing as tensorflow/compiler/mlir/lite/core/api/flatbuffer_conversions.cc, limited to
// the operators listed in kSupportedOps.
#include <algorithm>
#include <cstdarg>
#include <cstring>
#include <string>
#include <vector>

#include "builtin_ops.hpp"
#include "graph.hpp"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"

namespace xnnrt {

using namespace tfl;  // NOLINT

Graph::~Graph() {
  for (TfLiteTensor& t : tensors) {
    TfLiteIntArrayFree(t.dims);
    if (t.quantization.type == kTfLiteAffineQuantization && t.quantization.params) {
      auto* q = static_cast<TfLiteAffineQuantization*>(t.quantization.params);
      TfLiteFloatArrayFree(q->scale);
      TfLiteIntArrayFree(q->zero_point);
      std::free(q);
    }
  }
  for (NodeRec& n : nodes) {
    TfLiteIntArrayFree(n.node.inputs);
    TfLiteIntArrayFree(n.node.outputs);
    TfLiteIntArrayFree(n.node.intermediates);
    TfLiteIntArrayFree(n.node.temporaries);
    std::free(n.node.builtin_data);
  }
}

namespace {

namespace fb = ::tflite;

// The operator set of the WASM module (formerly the op resolver createOpResolver() of
// src/native/scanner/src/segmentation.cpp): builtin, accepted versions [min, max]
// (MutableOpResolver::AddBuiltin(op, reg, min, max)). scripts/check-model-ops.py reads this table.
struct SupportedOp {
  fb::BuiltinOperator op;
  int min_version, max_version;
};
constexpr SupportedOp kSupportedOps[] = {
    {fb::BuiltinOperator_CONV_2D, 1, 8},
    {fb::BuiltinOperator_DEPTHWISE_CONV_2D, 1, 7},
    {fb::BuiltinOperator_TRANSPOSE_CONV, 1, 5},
    {fb::BuiltinOperator_FULLY_CONNECTED, 1, 13},
    {fb::BuiltinOperator_BATCH_MATMUL, 1, 4},
    {fb::BuiltinOperator_MAX_POOL_2D, 1, 3},
    {fb::BuiltinOperator_ADD, 1, 5},
    {fb::BuiltinOperator_MUL, 1, 7},
    {fb::BuiltinOperator_MINIMUM, 1, 4},
    {fb::BuiltinOperator_RELU, 1, 3},
    {fb::BuiltinOperator_RELU_0_TO_1, 1, 1},
    {fb::BuiltinOperator_HARD_SWISH, 1, 1},
    {fb::BuiltinOperator_LOGISTIC, 1, 3},
    {fb::BuiltinOperator_SOFTMAX, 1, 3},
    {fb::BuiltinOperator_MEAN, 1, 3},
    {fb::BuiltinOperator_SUM, 1, 2},
    {fb::BuiltinOperator_REDUCE_PROD, 1, 2},
    {fb::BuiltinOperator_RESHAPE, 1, 1},
    {fb::BuiltinOperator_SHAPE, 1, 1},
    {fb::BuiltinOperator_EXPAND_DIMS, 1, 1},
    {fb::BuiltinOperator_CONCATENATION, 1, 4},
    {fb::BuiltinOperator_PACK, 1, 4},
    {fb::BuiltinOperator_TILE, 1, 3},
    {fb::BuiltinOperator_TRANSPOSE, 1, 7},
    {fb::BuiltinOperator_STRIDED_SLICE, 1, 8},
    {fb::BuiltinOperator_GATHER, 1, 7},
    {fb::BuiltinOperator_PAD, 1, 5},
    {fb::BuiltinOperator_RESIZE_BILINEAR, 1, 4},
    {fb::BuiltinOperator_QUANTIZE, 1, 3},
    {fb::BuiltinOperator_DEQUANTIZE, 1, 6},
    {fb::BuiltinOperator_CAST, 1, 7},
};

// flatbuffer_conversions.cc ConvertTensorType.
bool ConvertTensorType(fb::TensorType tensor_type, TfLiteType* type) {
  switch (tensor_type) {
    case fb::TensorType_FLOAT16:
      *type = kTfLiteFloat16;
      return true;
    case fb::TensorType_BFLOAT16:
      *type = kTfLiteBFloat16;
      return true;
    case fb::TensorType_FLOAT32:
      *type = kTfLiteFloat32;
      return true;
    case fb::TensorType_FLOAT64:
      *type = kTfLiteFloat64;
      return true;
    case fb::TensorType_INT16:
      *type = kTfLiteInt16;
      return true;
    case fb::TensorType_UINT16:
      *type = kTfLiteUInt16;
      return true;
    case fb::TensorType_INT32:
      *type = kTfLiteInt32;
      return true;
    case fb::TensorType_UINT32:
      *type = kTfLiteUInt32;
      return true;
    case fb::TensorType_UINT8:
      *type = kTfLiteUInt8;
      return true;
    case fb::TensorType_INT8:
      *type = kTfLiteInt8;
      return true;
    case fb::TensorType_INT64:
      *type = kTfLiteInt64;
      return true;
    case fb::TensorType_UINT64:
      *type = kTfLiteUInt64;
      return true;
    case fb::TensorType_STRING:
      *type = kTfLiteString;
      return true;
    case fb::TensorType_BOOL:
      *type = kTfLiteBool;
      return true;
    case fb::TensorType_COMPLEX64:
      *type = kTfLiteComplex64;
      return true;
    case fb::TensorType_COMPLEX128:
      *type = kTfLiteComplex128;
      return true;
    case fb::TensorType_RESOURCE:
      *type = kTfLiteResource;
      return true;
    case fb::TensorType_VARIANT:
      *type = kTfLiteVariant;
      return true;
    case fb::TensorType_INT4:
      *type = kTfLiteInt4;
      return true;
    default:
      *type = kTfLiteNoType;
      return false;
  }
}

bool SupportedTensorType(TfLiteType t) {
  switch (t) {
    case kTfLiteFloat32:
    case kTfLiteFloat16:
    case kTfLiteInt32:
    case kTfLiteUInt8:
    case kTfLiteInt64:
    case kTfLiteBool:
    case kTfLiteInt16:
    case kTfLiteInt8:
      return true;
    default:
      return false;
  }
}

// flatbuffer_conversions.cc ConvertActivation / ConvertPadding.
TfLiteFusedActivation ConvertActivation(fb::ActivationFunctionType activation) {
  switch (activation) {
    case fb::ActivationFunctionType_NONE:
      return kTfLiteActNone;
    case fb::ActivationFunctionType_RELU:
      return kTfLiteActRelu;
    case fb::ActivationFunctionType_RELU_N1_TO_1:
      return kTfLiteActReluN1To1;
    case fb::ActivationFunctionType_RELU6:
      return kTfLiteActRelu6;
    case fb::ActivationFunctionType_TANH:
      return kTfLiteActTanh;
    case fb::ActivationFunctionType_SIGN_BIT:
      return kTfLiteActSignBit;
  }
  return kTfLiteActNone;
}
TfLitePadding ConvertPadding(fb::Padding padding) {
  switch (padding) {
    case fb::Padding_SAME:
      return kTfLitePaddingSame;
    case fb::Padding_VALID:
      return kTfLitePaddingValid;
  }
  return kTfLitePaddingUnknown;
}

template <typename T>
T* Alloc() {  // BuiltinDataAllocator::AllocatePOD<T>(): value-initialized (zeroed)
  void* p = std::calloc(1, sizeof(T));
  return static_cast<T*>(p);
}

TfLiteIntArray* ToIntArray(const flatbuffers::Vector<int32_t>* v) {
  const int n = v ? static_cast<int>(v->size()) : 0;
  TfLiteIntArray* a = TfLiteIntArrayCreate(n);
  for (int i = 0; i < n; ++i) a->data[i] = v->Get(static_cast<flatbuffers::uoffset_t>(i));
  return a;
}

// flatbuffer_conversions.cc Parse* functions for the supported builtins.
bool ParseConv2D(const fb::Operator* op, void** builtin_data, std::string* error) {
  auto* p = Alloc<TfLiteConvParams>();
  if (const auto* s = op->builtin_options_as_Conv2DOptions()) {
    p->padding = ConvertPadding(s->padding());
    p->stride_width = s->stride_w();
    p->stride_height = s->stride_h();
    p->activation = ConvertActivation(s->fused_activation_function());
    p->dilation_width_factor = s->dilation_w_factor();
    p->dilation_height_factor = s->dilation_h_factor();
    if (!ConvertTensorType(s->quantized_bias_type(), &p->quantized_bias_type)) {
      std::free(p);
      *error = "CONV_2D: invalid quantized_bias_type";
      return false;
    }
  }
  *builtin_data = p;
  return true;
}

bool ParseDepthwiseConv2D(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteDepthwiseConvParams>();
  if (const auto* s = op->builtin_options_as_DepthwiseConv2DOptions()) {
    p->padding = ConvertPadding(s->padding());
    p->stride_width = s->stride_w();
    p->stride_height = s->stride_h();
    p->depth_multiplier = s->depth_multiplier();
    p->activation = ConvertActivation(s->fused_activation_function());
    p->dilation_width_factor = s->dilation_w_factor();
    p->dilation_height_factor = s->dilation_h_factor();
  }
  *builtin_data = p;
  return true;
}

bool ParseTransposeConv(const fb::Operator* op, void** builtin_data, std::string* error) {
  auto* p = Alloc<TfLiteTransposeConvParams>();
  if (const auto* s = op->builtin_options_as_TransposeConvOptions()) {
    p->padding = ConvertPadding(s->padding());
    p->stride_width = s->stride_w();
    p->stride_height = s->stride_h();
    p->activation = ConvertActivation(s->fused_activation_function());
    if (!ConvertTensorType(s->quantized_bias_type(), &p->quantized_bias_type)) {
      std::free(p);
      *error = "TRANSPOSE_CONV: invalid quantized_bias_type";
      return false;
    }
  }
  *builtin_data = p;
  return true;
}

bool ParseFullyConnected(const fb::Operator* op, void** builtin_data, std::string* error) {
  auto* p = Alloc<TfLiteFullyConnectedParams>();
  if (const auto* s = op->builtin_options_as_FullyConnectedOptions()) {
    p->activation = ConvertActivation(s->fused_activation_function());
    p->keep_num_dims = s->keep_num_dims();
    p->asymmetric_quantize_inputs = s->asymmetric_quantize_inputs();
    if (!ConvertTensorType(s->quantized_bias_type(), &p->quantized_bias_type)) {
      std::free(p);
      *error = "FULLY_CONNECTED: invalid quantized_bias_type";
      return false;
    }
    switch (s->weights_format()) {
      case fb::FullyConnectedOptionsWeightsFormat_DEFAULT:
        p->weights_format = kTfLiteFullyConnectedWeightsFormatDefault;
        break;
      case fb::FullyConnectedOptionsWeightsFormat_SHUFFLED4x16INT8:
        p->weights_format = kTfLiteFullyConnectedWeightsFormatShuffled4x16Int8;
        break;
      default:
        std::free(p);
        *error = "Unhandled fully-connected weights format.";
        return false;
    }
  }
  *builtin_data = p;
  return true;
}

bool ParseBatchMatMul(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteBatchMatMulParams>();
  if (const auto* s = op->builtin_options_as_BatchMatMulOptions()) {
    p->adj_x = s->adj_x();
    p->adj_y = s->adj_y();
    p->asymmetric_quantize_inputs = s->asymmetric_quantize_inputs();
  }
  *builtin_data = p;
  return true;
}

bool ParsePool(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLitePoolParams>();
  if (const auto* s = op->builtin_options_as_Pool2DOptions()) {
    p->padding = ConvertPadding(s->padding());
    p->stride_width = s->stride_w();
    p->stride_height = s->stride_h();
    p->filter_width = s->filter_width();
    p->filter_height = s->filter_height();
    p->activation = ConvertActivation(s->fused_activation_function());
  }
  *builtin_data = p;
  return true;
}

bool ParseAdd(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteAddParams>();
  if (const auto* s = op->builtin_options_as_AddOptions()) {
    p->activation = ConvertActivation(s->fused_activation_function());
    p->pot_scale_int16 = s->pot_scale_int16();
  }
  *builtin_data = p;
  return true;
}

bool ParseMul(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteMulParams>();
  if (const auto* s = op->builtin_options_as_MulOptions()) {
    p->activation = ConvertActivation(s->fused_activation_function());
  }
  *builtin_data = p;
  return true;
}

bool ParseSoftmax(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteSoftmaxParams>();
  if (const auto* s = op->builtin_options_as_SoftmaxOptions()) p->beta = s->beta();
  *builtin_data = p;
  return true;
}

bool ParseReducer(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteReducerParams>();
  if (const auto* s = op->builtin_options_as_ReducerOptions()) p->keep_dims = s->keep_dims();
  *builtin_data = p;
  return true;
}

bool ParseReshape(const fb::Operator* op, void** builtin_data, std::string* error) {
  auto* p = Alloc<TfLiteReshapeParams>();
  if (const auto* s = op->builtin_options_as_ReshapeOptions()) {
    if (const auto* new_shape = s->new_shape()) {
      // FlatBufferIntVectorToArray: fails if more than 8 dimensions.
      if (new_shape->size() > TFLITE_RESHAPE_PARAMS_MAX_DIMENSION_COUNT) {
        std::free(p);
        *error = "RESHAPE: too many dimensions in new_shape";
        return false;
      }
      for (unsigned i = 0; i < new_shape->size(); ++i) p->shape[i] = new_shape->Get(i);
      p->num_dimensions = static_cast<int>(new_shape->size());
    }
  }
  *builtin_data = p;
  return true;
}

bool ParseShape(const fb::Operator* op, void** builtin_data, std::string* error) {
  auto* p = Alloc<TfLiteShapeParams>();
  if (const auto* s = op->builtin_options_as_ShapeOptions()) {
    if (!ConvertTensorType(s->out_type(), &p->out_type)) {
      std::free(p);
      *error = "SHAPE: invalid out_type";
      return false;
    }
  }
  *builtin_data = p;
  return true;
}

bool ParseConcatenation(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteConcatenationParams>();
  if (const auto* s = op->builtin_options_as_ConcatenationOptions()) {
    p->activation = ConvertActivation(s->fused_activation_function());
    p->axis = s->axis();
  }
  *builtin_data = p;
  return true;
}

bool ParsePack(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLitePackParams>();
  if (const auto* s = op->builtin_options_as_PackOptions()) {
    p->values_count = s->values_count();
    p->axis = s->axis();
  }
  *builtin_data = p;
  return true;
}

bool ParseStridedSlice(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteStridedSliceParams>();
  if (const auto* s = op->builtin_options_as_StridedSliceOptions()) {
    p->begin_mask = s->begin_mask();
    p->end_mask = s->end_mask();
    p->ellipsis_mask = s->ellipsis_mask();
    p->new_axis_mask = s->new_axis_mask();
    p->shrink_axis_mask = s->shrink_axis_mask();
    p->offset = s->offset();
  }
  *builtin_data = p;
  return true;
}

bool ParseGather(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteGatherParams>();
  p->axis = 0;
  p->batch_dims = 0;
  if (const auto* s = op->builtin_options_as_GatherOptions()) {
    p->axis = s->axis();
    p->batch_dims = s->batch_dims();
  }
  *builtin_data = p;
  return true;
}

bool ParseResizeBilinear(const fb::Operator* op, void** builtin_data, std::string* /*error*/) {
  auto* p = Alloc<TfLiteResizeBilinearParams>();
  if (const auto* s = op->builtin_options_as_ResizeBilinearOptions()) {
    p->align_corners = s->align_corners();
    p->half_pixel_centers = s->half_pixel_centers();
  }
  *builtin_data = p;
  return true;
}

bool ParseCast(const fb::Operator* op, void** builtin_data, std::string* error) {
  auto* p = Alloc<TfLiteCastParams>();
  if (const auto* s = op->builtin_options_as_CastOptions()) {
    if (!ConvertTensorType(s->in_data_type(), &p->in_data_type) ||
        !ConvertTensorType(s->out_data_type(), &p->out_data_type)) {
      std::free(p);
      *error = "CAST: invalid data type";
      return false;
    }
  }
  *builtin_data = p;
  return true;
}

// ParseOpData (flatbuffer_conversions.cc) for the supported builtins, one Parse* function per
// options table as in TFLite. builtin_data stays null for ops without options (RELU, RELU_0_TO_1,
// HARD_SWISH, LOGISTIC, MINIMUM, PAD, TILE, TRANSPOSE, EXPAND_DIMS, QUANTIZE, DEQUANTIZE), as in
// TFLite.
bool ParseOpData(const fb::Operator* op, fb::BuiltinOperator code, void** builtin_data, std::string* error) {
  *builtin_data = nullptr;
  switch (code) {
    case fb::BuiltinOperator_CONV_2D:
      return ParseConv2D(op, builtin_data, error);
    case fb::BuiltinOperator_DEPTHWISE_CONV_2D:
      return ParseDepthwiseConv2D(op, builtin_data, error);
    case fb::BuiltinOperator_TRANSPOSE_CONV:
      return ParseTransposeConv(op, builtin_data, error);
    case fb::BuiltinOperator_FULLY_CONNECTED:
      return ParseFullyConnected(op, builtin_data, error);
    case fb::BuiltinOperator_BATCH_MATMUL:
      return ParseBatchMatMul(op, builtin_data, error);
    case fb::BuiltinOperator_MAX_POOL_2D:
      return ParsePool(op, builtin_data, error);
    case fb::BuiltinOperator_ADD:
      return ParseAdd(op, builtin_data, error);
    case fb::BuiltinOperator_MUL:
      return ParseMul(op, builtin_data, error);
    case fb::BuiltinOperator_SOFTMAX:
      return ParseSoftmax(op, builtin_data, error);
    case fb::BuiltinOperator_MEAN:
    case fb::BuiltinOperator_SUM:
    case fb::BuiltinOperator_REDUCE_PROD:
      return ParseReducer(op, builtin_data, error);
    case fb::BuiltinOperator_RESHAPE:
      return ParseReshape(op, builtin_data, error);
    case fb::BuiltinOperator_SHAPE:
      return ParseShape(op, builtin_data, error);
    case fb::BuiltinOperator_CONCATENATION:
      return ParseConcatenation(op, builtin_data, error);
    case fb::BuiltinOperator_PACK:
      return ParsePack(op, builtin_data, error);
    case fb::BuiltinOperator_STRIDED_SLICE:
      return ParseStridedSlice(op, builtin_data, error);
    case fb::BuiltinOperator_GATHER:
      return ParseGather(op, builtin_data, error);
    case fb::BuiltinOperator_RESIZE_BILINEAR:
      return ParseResizeBilinear(op, builtin_data, error);
    case fb::BuiltinOperator_CAST:
      return ParseCast(op, builtin_data, error);
    default:
      return true;
  }
}

// interpreter_builder.cc ParseQuantization (blockwise quantization rejected).
bool ParseQuantization(const fb::QuantizationParameters* src, TfLiteQuantization* quantization,
                       const std::vector<int>& dims, std::string* error) {
  quantization->type = kTfLiteNoQuantization;
  quantization->params = nullptr;
  if (src && src->details_type() == fb::QuantizationDetails_BlockwiseQuantization) {
    *error = "blockwise quantization is not supported by xnnrt";
    return false;
  }
  if (!src || !src->scale() || src->scale()->size() == 0) return true;
  if (!src->zero_point()) {
    *error = "Quantization parameters has non-null scale but null zero_point.";
    return false;
  }
  if (src->scale()->size() != src->zero_point()->size()) {
    *error = "QuantizationParam has different number of zero_point and scale values.";
    return false;
  }
  const flatbuffers::uoffset_t num_scales = src->scale()->size();
  const flatbuffers::uoffset_t num_zero_points = src->zero_point()->size();
  bool all_zero_points_same = true;
  const int32_t zero_point = static_cast<int32_t>(src->zero_point()->Get(0));
  for (flatbuffers::uoffset_t i = 1; i < num_zero_points && all_zero_points_same; ++i) {
    all_zero_points_same &= (static_cast<int32_t>(src->zero_point()->Get(i)) == zero_point);
  }
  if (src->quantized_dimension() < 0 ||
      (!dims.empty() && src->quantized_dimension() >= static_cast<int>(dims.size()))) {
    *error = "quantized_dimension out of range.";
    return false;
  }
  if (num_scales != 1 && (!dims.empty() && num_scales != static_cast<size_t>(dims[Ix(src->quantized_dimension())]))) {
    *error = "num_scales must be 1 for per-layer quantization, or the quantized dimension size.";
    return false;
  }
  quantization->type = kTfLiteAffineQuantization;
  auto* affine = static_cast<TfLiteAffineQuantization*>(std::malloc(sizeof(TfLiteAffineQuantization)));
  affine->scale = TfLiteFloatArrayCreate(static_cast<int>(num_scales));
  for (flatbuffers::uoffset_t i = 0; i < num_scales; ++i) affine->scale->data[i] = src->scale()->Get(i);
  if (all_zero_points_same) {
    affine->zero_point = TfLiteIntArrayCreate(1);
    affine->zero_point->data[0] = zero_point;
  } else {
    affine->zero_point = TfLiteIntArrayCreate(static_cast<int>(num_scales));
    for (flatbuffers::uoffset_t i = 0; i < num_scales; ++i)
      affine->zero_point->data[i] = static_cast<int32_t>(src->zero_point()->Get(i));
  }
  affine->quantized_dimension = src->quantized_dimension();
  quantization->params = affine;
  return true;
}

// core/subgraph.cc GetLegacyQuantization.
TfLiteQuantizationParams GetLegacyQuantization(const TfLiteQuantization& quantization) {
  TfLiteQuantizationParams legacy = {0.0f, 0};
  if (quantization.type != kTfLiteAffineQuantization) return legacy;
  auto* affine = static_cast<TfLiteAffineQuantization*>(quantization.params);
  if (!affine || !affine->scale || !affine->zero_point || affine->scale->size != 1) return legacy;
  legacy.scale = affine->scale->data[0];
  legacy.zero_point = affine->zero_point->data[0];
  return legacy;
}

std::string Fmt(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
std::string Fmt(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  return buf;
}

// FlatBufferModel::BuildFromBuffer: structural verification of the whole buffer with the official
// flatbuffers::Verifier and the generated tflite::Model verifier (VerifyModelBuffer, which also
// checks the "TFL3" file identifier). Identifier-less flatbuffers (TFLite test utilities) are accepted only with
// Options::allow_missing_identifier; the same verification then runs without the identifier.
const fb::Model* VerifyModel(const uint8_t* data, size_t size, bool allow_missing_identifier, std::string* error) {
  if (size < 8 || size > FLATBUFFERS_MAX_BUFFER_SIZE) {
    *error = "invalid .tflite file (size)";
    return nullptr;
  }
  flatbuffers::Verifier verifier(data, size);
  const bool has_identifier = flatbuffers::BufferHasIdentifier(data, fb::ModelIdentifier());
  if (!has_identifier && !allow_missing_identifier) {
    // tflite::FlatBufferModel::BuildFromBuffer (CheckModelIdentifier) rejects these too.
    *error =
        Fmt("Model provided has model identifier '%c%c%c%c', should be 'TFL3'", data[4], data[5], data[6], data[7]);
    return nullptr;
  }
  if (has_identifier ? !fb::VerifyModelBuffer(verifier) : !verifier.VerifyBuffer<fb::Model>(nullptr)) {
    *error = "invalid .tflite file (flatbuffers::Verifier rejected the buffer)";
    return nullptr;
  }
  return fb::GetModel(data);
}

// InterpreterBuilder checks on a verified model: schema version, one subgraph with tensors.
bool CheckModelStructure(const fb::Model* model, std::string* error) {
  if (model->version() != 3) {  // TFLITE_SCHEMA_VERSION
    *error = Fmt("unsupported model schema version %u (expected 3)", model->version());
    return false;
  }
  if (!model->subgraphs() || model->subgraphs()->size() != 1) {
    *error = "xnnrt supports models with exactly one subgraph";
    return false;
  }
  if (!model->subgraphs()->Get(0)->tensors()) {
    *error = "Did not get tensors in subgraph 0.";
    return false;
  }
  return true;
}

// Metadata (only "reduced_precision_support" is read, by the delegate).
void ReadMetadata(const fb::Model* model, Graph* g) {
  const auto* buffers = model->buffers();
  if (!model->metadata() || !buffers) return;
  for (const auto* m : *model->metadata()) {
    if (!m->name() || m->buffer() >= buffers->size()) continue;
    const auto* b = buffers->Get(m->buffer());
    if (b && b->data()) {
      g->metadata[m->name()->str()] = std::string(reinterpret_cast<const char*>(b->data()->data()), b->data()->size());
    }
  }
}

// Operator codes -> builtin code + version (checked against the supported set in ReadNode).
std::vector<TfLiteRegistration> ReadOperatorCodes(const fb::Model* model) {
  std::vector<TfLiteRegistration> regs;
  const auto* opcodes = model->operator_codes();
  if (!opcodes) return regs;
  regs.reserve(opcodes->size());
  for (const auto* oc : *opcodes) {
    // schema_utils.cc GetBuiltinCode: max(builtin_code, deprecated_builtin_code)
    const int code = std::max<int>(oc->builtin_code(), oc->deprecated_builtin_code());
    TfLiteRegistration r;
    r.builtin_code = code;
    r.version = oc->version();
    regs.push_back(r);
  }
  return regs;
}

// get_readonly_data: the constant data of tensor `i`, or null data for a read-write tensor.
bool TensorBufferData(const uint8_t* data, size_t size, const fb::Model* model, const fb::Tensor* src, size_t i,
                      const char** buffer_data, size_t* buffer_size, std::string* error) {
  *buffer_data = nullptr;
  *buffer_size = 0;
  if (src->buffer() == 0) return true;
  const auto* buffers = model->buffers();
  if (!buffers || src->buffer() >= buffers->size()) {
    *error = Fmt("Tensor %zu specifies out of range buffer %u.", i, src->buffer());
    return false;
  }
  const auto* b = buffers->Get(src->buffer());
  if (!b) return true;
  if (const auto* array = b->data()) {
    *buffer_size = array->size();
    *buffer_data = reinterpret_cast<const char*>(array->data());
  } else if (b->offset() > 1) {
    if (b->offset() + b->size() > size) {
      *error = Fmt("Constant buffer %u specified an out of range offset.", src->buffer());
      return false;
    }
    *buffer_size = static_cast<size_t>(b->size());  // <= size, checked above
    *buffer_data = reinterpret_cast<const char*>(data) + b->offset();
  }
  return true;
}

// One tensor of ParseTensors.
bool ReadTensor(const uint8_t* data, size_t size, const fb::Model* model, const fb::Tensor* src, size_t i, Graph* g,
                std::string* error) {
  TfLiteTensor& t = g->tensors[i];
  std::vector<int> dims;
  if (src->shape()) dims.assign(src->shape()->begin(), src->shape()->end());
  t.dims = TfLiteIntArrayCreate(static_cast<int>(dims.size()));
  for (size_t d = 0; d < dims.size(); ++d) t.dims->data[d] = dims[d];
  if (!ConvertTensorType(src->type(), &t.type) || !SupportedTensorType(t.type)) {
    *error = Fmt("tensor %zu: unsupported type %s", i, fb::EnumNameTensorType(src->type()));
    return false;
  }
  g->tensor_names[i] = src->name() ? src->name()->str() : std::string();
  t.name = g->tensor_names[i].c_str();
  if (!ParseQuantization(src->quantization(), &t.quantization, dims, error)) {
    *error = Fmt("tensor %zu: ", i) + *error;
    return false;
  }
  t.params = GetLegacyQuantization(t.quantization);
  if (src->sparsity()) {
    *error = Fmt("tensor %zu: sparse tensors are not supported by xnnrt", i);
    return false;
  }
  if (src->is_variable()) {
    *error = Fmt("tensor %zu: variable tensors are not supported by xnnrt", i);
    return false;
  }
  const size_t required = static_cast<size_t>(NumElements(t.dims)) * TfLiteTypeGetSize(t.type);
  const char* buffer_data = nullptr;
  size_t buffer_size = 0;
  if (!TensorBufferData(data, size, model, src, i, &buffer_data, &buffer_size, error)) return false;
  if (buffer_data) {
    // SetTensorParametersReadOnly
    if (required != buffer_size) {
      *error = Fmt("Tensor %zu is invalidly specified in schema (%zu bytes, %zu expected).", i, buffer_size, required);
      return false;
    }
    t.data.raw_const = buffer_data;
    t.bytes = buffer_size;
    t.allocation_type = kTfLiteMmapRo;
  } else {
    // SetTensorParametersReadWrite (no variables)
    t.data.raw = nullptr;
    t.bytes = required;
    t.allocation_type = kTfLiteArenaRw;
  }
  return true;
}

bool ValidTensorIndices(const std::vector<int>& indices, size_t num_tensors) {
  for (int t : indices)
    if (t < 0 || t >= static_cast<int>(num_tensors)) return false;
  return true;
}

// Subgraph inputs and outputs.
bool ReadGraphIO(const fb::SubGraph* sg, size_t num_tensors, Graph* g, std::string* error) {
  if (sg->inputs()) g->inputs.assign(sg->inputs()->begin(), sg->inputs()->end());
  if (sg->outputs()) g->outputs.assign(sg->outputs()->begin(), sg->outputs()->end());
  if (!ValidTensorIndices(g->inputs, num_tensors)) {
    *error = "invalid input tensor index";
    return false;
  }
  if (!ValidTensorIndices(g->outputs, num_tensors)) {
    *error = "invalid output tensor index";
    return false;
  }
  return true;
}

// MutableOpResolver::FindOp of InterpreterBuilder, against kSupportedOps.
bool FindSupportedOp(const TfLiteRegistration& reg, unsigned i, std::string* error) {
  const auto code = static_cast<fb::BuiltinOperator>(reg.builtin_code);
  if (code == fb::BuiltinOperator_CUSTOM) {
    *error = Fmt("node %u: custom operators are not supported by xnnrt", i);
    return false;
  }
  const SupportedOp* sup = nullptr;
  for (const SupportedOp& s : kSupportedOps)
    if (s.op == code) sup = &s;
  if (!sup || reg.version < sup->min_version || reg.version > sup->max_version) {
    *error =
        Fmt("Didn't find op for builtin opcode '%s' version '%d' (node %u): not supported "
            "by xnnrt",
            fb::EnumNameBuiltinOperator(code), reg.version, i);
    return false;
  }
  return true;
}

// Node checks after construction: tensor indices in range, no intermediates, no constant INT8
// DEQUANTIZE.
bool CheckNode(const NodeRec& rec, fb::BuiltinOperator code, unsigned i, const Graph& g, std::string* error) {
  const size_t num_tensors = g.tensors.size();
  for (const TfLiteIntArray* a : {rec.node.inputs, rec.node.outputs}) {
    for (int k = 0; k < a->size; ++k) {
      const int t = a->data[k];
      if (t != kTfLiteOptionalTensor && (t < 0 || t >= static_cast<int>(num_tensors))) {
        *error = Fmt("node %u: tensor index %d out of range", i, t);
        return false;
      }
    }
  }
  if (rec.node.intermediates->size != 0) {
    *error = Fmt("node %u: intermediate tensors are not supported by xnnrt", i);
    return false;
  }
  // xnnrt: the delegate's static INT8 -> FP32 unpacking (DequantizeInt8 /
  // PerChannelDequantizeInt8 in Delegate::PrepareOpsToDelegate) is not ported (not used by the
  // supported models): reject constant affine-quantized INT8 DEQUANTIZE inputs here.
  if (code == fb::BuiltinOperator_DEQUANTIZE && rec.node.inputs->size == 1) {
    const TfLiteTensor& in = g.tensors[Ix(rec.node.inputs->data[0])];
    if (in.type == kTfLiteInt8 && in.allocation_type == kTfLiteMmapRo && in.quantization.params != nullptr) {
      *error =
          Fmt("node %u: DEQUANTIZE of a constant INT8 tensor (static weight unpacking) is "
              "not supported by xnnrt",
              i);
      return false;
    }
  }
  return true;
}

// One node of ParseNodes.
bool ReadNode(const fb::Operator* op, unsigned i, const std::vector<TfLiteRegistration>& regs, Graph* g,
              std::string* error) {
  const unsigned index = op->opcode_index();
  if (index >= regs.size()) {
    *error = Fmt("Missing registration for opcode_index %u", index);
    return false;
  }
  const TfLiteRegistration& reg = regs[index];
  if (!FindSupportedOp(reg, i, error)) return false;
  const auto code = static_cast<fb::BuiltinOperator>(reg.builtin_code);
  NodeRec rec;
  rec.reg = reg;
  rec.node.inputs = ToIntArray(op->inputs());
  rec.node.outputs = ToIntArray(op->outputs());
  rec.node.intermediates = ToIntArray(op->intermediates());
  rec.node.temporaries = TfLiteIntArrayCreate(0);
  g->nodes.push_back(rec);  // owns the arrays from here (freed by ~Graph)
  std::string perr;
  if (!ParseOpData(op, code, &g->nodes.back().node.builtin_data, &perr)) {
    *error = Fmt("node %u: ", i) + perr;
    return false;
  }
  return CheckNode(rec, code, i, *g, error);
}

}  // namespace

bool ReadModel(const uint8_t* data, size_t size, bool allow_missing_identifier, Graph* g, std::string* error,
               bool* invalid_buffer) {
  // FlatBufferModel::BuildFromBuffer: the buffer itself.
  const fb::Model* model = VerifyModel(data, size, allow_missing_identifier, error);
  *invalid_buffer = model == nullptr;
  if (!model) return false;
  // InterpreterBuilder from here on.
  if (!CheckModelStructure(model, error)) return false;
  const fb::SubGraph* sg = model->subgraphs()->Get(0);
  ReadMetadata(model, g);
  const std::vector<TfLiteRegistration> regs = ReadOperatorCodes(model);

  // Tensors (ParseTensors).
  const size_t num_tensors = sg->tensors()->size();
  g->tensors.resize(num_tensors);
  g->tensor_names.resize(num_tensors);
  for (size_t i = 0; i < num_tensors; ++i) {
    const fb::Tensor* src = sg->tensors()->Get(static_cast<flatbuffers::uoffset_t>(i));
    if (!ReadTensor(data, size, model, src, i, g, error)) return false;
  }
  if (!ReadGraphIO(sg, num_tensors, g, error)) return false;

  // Nodes (ParseNodes).
  if (sg->operators()) {
    g->nodes.reserve(sg->operators()->size());
    for (unsigned i = 0; i < sg->operators()->size(); ++i)
      if (!ReadNode(sg->operators()->Get(i), i, regs, g, error)) return false;
  }
  return true;
}

}  // namespace xnnrt
