// Copyright 2015-2025 The TensorFlow Authors; modifications for xnnrt. Apache License 2.0.
//
// Internal TFLite-compatible C structures (subset), in namespace xnnrt::tfl.
//
// The XNNPACK delegate port (xnnpack_delegate.cpp) and the kernels (kernels.cpp) are written
// against these structures so that their code stays line-by-line comparable with the
// TensorFlow Lite 2.20.0 sources they come from:
//   tensorflow/compiler/mlir/lite/core/c/tflite_types.h   (TfLiteType, TfLiteQuantizationParams)
//   tensorflow/lite/core/c/common.h                       (TfLiteIntArray, TfLiteTensor, ...)
//   tensorflow/compiler/mlir/lite/core/c/builtin_op_data.h (TfLite*Params)
//   tensorflow/lite/kernels/kernel_util.h, padding.h       (small helpers)
// Enum values are identical to TFLite's. Only the fields xnnrt reads are present; the structs
// are NOT layout-compatible with TFLite's and live in their own namespace (no ODR clash when a
// test binary links both xnnrt and TFLite).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>

namespace xnnrt {

// Vector index from the int indices TFLite uses (callers have checked them).
inline size_t Ix(int i) { return static_cast<size_t>(i); }
inline size_t Ix64(int64_t i) { return static_cast<size_t>(i); }

namespace tfl {

// --- tflite_types.h / common.h ------------------------------------------------------------------
typedef enum TfLiteStatus {
  kTfLiteOk = 0,
  kTfLiteError = 1,
  kTfLiteDelegateError = 2,
  kTfLiteApplicationError = 3,
  kTfLiteOutputShapeNotKnown = 9,
} TfLiteStatus;

typedef enum {
  kTfLiteNoType = 0,
  kTfLiteFloat32 = 1,
  kTfLiteInt32 = 2,
  kTfLiteUInt8 = 3,
  kTfLiteInt64 = 4,
  kTfLiteString = 5,
  kTfLiteBool = 6,
  kTfLiteInt16 = 7,
  kTfLiteComplex64 = 8,
  kTfLiteInt8 = 9,
  kTfLiteFloat16 = 10,
  kTfLiteFloat64 = 11,
  kTfLiteComplex128 = 12,
  kTfLiteUInt64 = 13,
  kTfLiteResource = 14,
  kTfLiteVariant = 15,
  kTfLiteUInt32 = 16,
  kTfLiteUInt16 = 17,
  kTfLiteInt4 = 18,
  kTfLiteBFloat16 = 19,
} TfLiteType;

const char* TfLiteTypeGetName(TfLiteType type);
size_t TfLiteTypeGetSize(TfLiteType type);  // 0 for unsupported types

typedef struct TfLiteQuantizationParams {
  float scale;
  int32_t zero_point;
} TfLiteQuantizationParams;

typedef struct TfLiteIntArray {
  int size;
  int data[];
} TfLiteIntArray;

typedef struct TfLiteFloatArray {
  int size;
  float data[];
} TfLiteFloatArray;

TfLiteIntArray* TfLiteIntArrayCreate(int size);
TfLiteIntArray* TfLiteIntArrayCopy(const TfLiteIntArray* src);
void TfLiteIntArrayFree(TfLiteIntArray* a);
int TfLiteIntArrayEqual(const TfLiteIntArray* a, const TfLiteIntArray* b);
int TfLiteIntArrayEqualsArray(const TfLiteIntArray* a, int b_size, const int b_data[]);
TfLiteFloatArray* TfLiteFloatArrayCreate(int size);
void TfLiteFloatArrayFree(TfLiteFloatArray* a);

struct IntArrayDeleter {
  void operator()(TfLiteIntArray* a) const { TfLiteIntArrayFree(a); }
};
using IntArrayUniquePtr = std::unique_ptr<TfLiteIntArray, IntArrayDeleter>;

// tensorflow/lite/util.h BuildTfLiteArray (used by the delegate's FULLY_CONNECTED visitor).
template <typename T>
IntArrayUniquePtr BuildTfLiteArray(std::initializer_list<T> values) {
  IntArrayUniquePtr a(TfLiteIntArrayCreate(static_cast<int>(values.size())));
  int i = 0;
  for (T v : values) a->data[i++] = static_cast<int>(v);
  return a;
}

typedef enum TfLiteQuantizationType {
  kTfLiteNoQuantization = 0,
  kTfLiteAffineQuantization = 1,
  kTfLiteBlockwiseQuantization = 2,
} TfLiteQuantizationType;

typedef struct TfLiteQuantization {
  TfLiteQuantizationType type;
  void* params;
} TfLiteQuantization;

typedef struct TfLiteAffineQuantization {
  TfLiteFloatArray* scale;
  TfLiteIntArray* zero_point;
  int32_t quantized_dimension;
} TfLiteAffineQuantization;

// Never produced by xnnrt's reader (blockwise models are rejected); declared so that the
// delegate port keeps its original structure.
typedef struct TfLiteBlockwiseQuantization {
  int32_t scale;
  int32_t zero_point;
  int32_t blocksize;
  int32_t quantized_dimension;
} TfLiteBlockwiseQuantization;

typedef union TfLitePtrUnion {
  int32_t* i32;
  uint32_t* u32;
  int64_t* i64;
  uint64_t* u64;
  float* f;
  uint16_t* f16;
  double* f64;
  char* raw;
  const char* raw_const;
  uint8_t* uint8;
  bool* b;
  int16_t* i16;
  uint16_t* ui16;
  int8_t* int8;
  void* data;
} TfLitePtrUnion;

typedef enum TfLiteAllocationType {
  kTfLiteMemNone = 0,
  kTfLiteMmapRo,
  kTfLiteArenaRw,
  kTfLiteArenaRwPersistent,
  kTfLiteDynamic,
  kTfLitePersistentRo,
  kTfLiteCustom,
  kTfLiteVariantObject,
  kTfLiteNonCpu,
} TfLiteAllocationType;

typedef struct TfLiteTensor {
  TfLiteType type = kTfLiteNoType;
  TfLitePtrUnion data = {nullptr};
  TfLiteIntArray* dims = nullptr;
  TfLiteQuantizationParams params = {0.0f, 0};
  TfLiteAllocationType allocation_type = kTfLiteMemNone;
  size_t bytes = 0;
  const char* name = "";
  TfLiteQuantization quantization = {kTfLiteNoQuantization, nullptr};
  const void* sparsity = nullptr;  // sparse models are rejected by the reader
  bool is_variable = false;
} TfLiteTensor;

constexpr int kTfLiteOptionalTensor = -1;

typedef struct TfLiteNode {
  TfLiteIntArray* inputs = nullptr;
  TfLiteIntArray* outputs = nullptr;
  TfLiteIntArray* intermediates = nullptr;
  TfLiteIntArray* temporaries = nullptr;
  void* user_data = nullptr;
  void* builtin_data = nullptr;
  const void* custom_initial_data = nullptr;
  int custom_initial_data_size = 0;
} TfLiteNode;

typedef struct TfLiteRegistration {
  int32_t builtin_code = 0;
  int version = 1;
  const char* custom_name = nullptr;
} TfLiteRegistration;

// The delegate port calls the TfLiteContext "API" through function pointers, as the original.
typedef struct TfLiteContext {
  size_t tensors_size = 0;
  TfLiteTensor* tensors = nullptr;
  void* impl_ = nullptr;
  void* profiler = nullptr;  // always null: no profiling in xnnrt
  TfLiteStatus (*GetExecutionPlan)(struct TfLiteContext*, TfLiteIntArray**) = nullptr;
  TfLiteStatus (*GetNodeAndRegistration)(struct TfLiteContext*, int, TfLiteNode**, TfLiteRegistration**) = nullptr;
  TfLiteStatus (*GetModelMetadata)(const struct TfLiteContext*, const char*, const char**, size_t*) = nullptr;
  // Takes ownership of new_size (as TfLiteContext::ResizeTensor).
  TfLiteStatus (*ResizeTensor)(struct TfLiteContext*, TfLiteTensor*, TfLiteIntArray*) = nullptr;
  void (*ReportError)(struct TfLiteContext*, const char*, ...) = nullptr;
} TfLiteContext;

#define TF_LITE_KERNEL_LOG(context, ...)                                                                           \
  do {                                                                                                             \
    if ((context) != nullptr && (context)->ReportError != nullptr) (context)->ReportError((context), __VA_ARGS__); \
  } while (false)
#define TF_LITE_MAYBE_KERNEL_LOG(context, ...) TF_LITE_KERNEL_LOG(context, __VA_ARGS__)
#define TF_LITE_ENSURE_STATUS(a)    \
  do {                              \
    const TfLiteStatus s_ = (a);    \
    if (s_ != kTfLiteOk) return s_; \
  } while (0)

// --- builtin_op_data.h (fields read by xnnrt) ---------------------------------------------------
typedef enum { kTfLitePaddingUnknown = 0, kTfLitePaddingSame, kTfLitePaddingValid } TfLitePadding;

typedef struct {
  int width;
  int height;
  int width_offset;
  int height_offset;
} TfLitePaddingValues;

typedef enum {
  kTfLiteActNone = 0,
  kTfLiteActRelu,
  kTfLiteActReluN1To1,
  kTfLiteActRelu6,
  kTfLiteActTanh,
  kTfLiteActSignBit,
  kTfLiteActSigmoid,
} TfLiteFusedActivation;

typedef struct {
  TfLitePadding padding;
  int stride_width;
  int stride_height;
  int dilation_width_factor;
  int dilation_height_factor;
  TfLiteFusedActivation activation;
  TfLiteType quantized_bias_type;
} TfLiteConvParams;

typedef struct {
  TfLitePadding padding;
  int stride_width;
  int stride_height;
  int depth_multiplier;
  TfLiteFusedActivation activation;
  int dilation_width_factor;
  int dilation_height_factor;
} TfLiteDepthwiseConvParams;

typedef struct {
  TfLitePadding padding;
  int stride_width;
  int stride_height;
  int filter_width;
  int filter_height;
  TfLiteFusedActivation activation;
} TfLitePoolParams;

typedef enum {
  kTfLiteFullyConnectedWeightsFormatDefault = 0,
  kTfLiteFullyConnectedWeightsFormatShuffled4x16Int8 = 1,
} TfLiteFullyConnectedWeightsFormat;

typedef struct {
  TfLiteFusedActivation activation;
  TfLiteFullyConnectedWeightsFormat weights_format;
  bool keep_num_dims;
  bool asymmetric_quantize_inputs;
  TfLiteType quantized_bias_type;
} TfLiteFullyConnectedParams;

typedef struct {
  TfLiteFusedActivation activation;
  bool pot_scale_int16;
} TfLiteAddParams;

typedef struct {
  TfLiteFusedActivation activation;
} TfLiteMulParams;

// Only referenced by unreachable branches of the verbatim delegate code (DIV, SUB, LEAKY_RELU,
// GELU are not in the supported op set).
typedef struct {
  TfLiteFusedActivation activation;
} TfLiteDivParams;
typedef struct {
  TfLiteFusedActivation activation;
  bool pot_scale_int16;
} TfLiteSubParams;
typedef struct {
  float alpha;
} TfLiteLeakyReluParams;
typedef struct {
  bool approximate;
} TfLiteGeluParams;

typedef struct {
  bool keep_dims;
} TfLiteReducerParams;

#define TFLITE_RESHAPE_PARAMS_MAX_DIMENSION_COUNT 8
typedef struct {
  int32_t shape[TFLITE_RESHAPE_PARAMS_MAX_DIMENSION_COUNT];
  int num_dimensions;
} TfLiteReshapeParams;

typedef struct {
  float beta;
} TfLiteSoftmaxParams;

typedef struct {
  int axis;
  TfLiteFusedActivation activation;
} TfLiteConcatenationParams;

typedef struct {
  int begin_mask;
  int end_mask;
  int ellipsis_mask;
  int new_axis_mask;
  int shrink_axis_mask;
  bool offset;
} TfLiteStridedSliceParams;

typedef struct {
  TfLitePadding padding;
  int stride_width;
  int stride_height;
  TfLiteFusedActivation activation;
  TfLiteType quantized_bias_type;
} TfLiteTransposeConvParams;

typedef struct {
  bool align_corners;
  bool half_pixel_centers;
} TfLiteResizeBilinearParams;

typedef struct {
  bool adj_x;
  bool adj_y;
  bool asymmetric_quantize_inputs;
} TfLiteBatchMatMulParams;

typedef struct {
  int axis;
  int batch_dims;
} TfLiteGatherParams;

typedef struct {
  int values_count;
  int axis;
} TfLitePackParams;

typedef struct {
  TfLiteType out_type;
} TfLiteShapeParams;

typedef struct {
  TfLiteType in_data_type;
  TfLiteType out_data_type;
} TfLiteCastParams;

// --- kernel_util.h ------------------------------------------------------------------------------
inline int NumDimensions(const TfLiteTensor* t) { return t->dims->size; }
inline int SizeOfDimension(const TfLiteTensor* t, int dim) { return t->dims->data[dim]; }
inline int NumInputs(const TfLiteNode* node) { return node->inputs->size; }
inline int NumOutputs(const TfLiteNode* node) { return node->outputs->size; }
inline int64_t NumElements(const TfLiteIntArray* dims) {
  int64_t count = 1;
  for (int i = 0; i < dims->size; ++i) count *= dims->data[i];
  return count;
}
inline int64_t NumElements(const TfLiteTensor* t) { return NumElements(t->dims); }
template <typename T>
inline T* GetTensorData(TfLiteTensor* t) {
  return t != nullptr ? reinterpret_cast<T*>(t->data.raw) : nullptr;
}
template <typename T>
inline const T* GetTensorData(const TfLiteTensor* t) {
  return t != nullptr ? reinterpret_cast<const T*>(t->data.raw) : nullptr;
}
inline bool IsConstantTensor(const TfLiteTensor* t) { return t->allocation_type == kTfLiteMmapRo; }
inline bool IsConstantOrPersistentTensor(const TfLiteTensor* t) {
  return IsConstantTensor(t) || t->allocation_type == kTfLitePersistentRo;
}

// --- padding.h (verbatim logic) -----------------------------------------------------------------
inline int ComputePaddingWithOffset(int stride, int dilation_rate, int in_size, int filter_size, int out_size,
                                    int* offset) {
  int effective_filter_size = (filter_size - 1) * dilation_rate + 1;
  int total_padding = ((out_size - 1) * stride + effective_filter_size - in_size);
  total_padding = total_padding > 0 ? total_padding : 0;
  *offset = total_padding % 2;
  return total_padding / 2;
}

inline int ComputeOutSize(TfLitePadding padding, int image_size, int filter_size, int stride, int dilation_rate = 1) {
  int effective_filter_size = (filter_size - 1) * dilation_rate + 1;
  if (stride == 0) return 0;
  switch (padding) {
    case kTfLitePaddingSame:
      return (image_size + stride - 1) / stride;
    case kTfLitePaddingValid:
      return (image_size + stride - effective_filter_size) / stride;
    default:
      return 0;
  }
}

inline TfLitePaddingValues ComputePaddingHeightWidth(int stride_height, int stride_width, int dilation_rate_height,
                                                     int dilation_rate_width, int in_height, int in_width,
                                                     int filter_height, int filter_width, TfLitePadding padding,
                                                     int* out_height, int* out_width) {
  *out_width = ComputeOutSize(padding, in_width, filter_width, stride_width, dilation_rate_width);
  *out_height = ComputeOutSize(padding, in_height, filter_height, stride_height, dilation_rate_height);
  TfLitePaddingValues padding_values;
  int offset = 0;
  padding_values.height =
      ComputePaddingWithOffset(stride_height, dilation_rate_height, in_height, filter_height, *out_height, &offset);
  padding_values.height_offset = offset;
  padding_values.width =
      ComputePaddingWithOffset(stride_width, dilation_rate_width, in_width, filter_width, *out_width, &offset);
  padding_values.width_offset = offset;
  return padding_values;
}

}  // namespace tfl
}  // namespace xnnrt
