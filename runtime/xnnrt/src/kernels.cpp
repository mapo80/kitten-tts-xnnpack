// Copyright 2017-2025 The TensorFlow Authors. All Rights Reserved.
// Modifications for xnnrt. Licensed under the Apache License 2.0.
//
// Ports of the TensorFlow Lite 2.20.0 kernels run by the WASM build for the nodes the XNNPACK
// delegate leaves to TFLite (see kernels.hpp). Source files are named in each section. All
// kernels except DEPTHWISE_CONV_2D (hybrid) only move or convert data exactly (copies, integer
// shape arithmetic, exact type conversions), so any correct port is bit-identical; the hybrid
// depthwise convolution is a line-by-line port of the portable code path (see its section).
//
// Float semantics: this file must be compiled without floating-point contraction
// (-ffp-contract=off, also forced below with a pragma) because the WASM build has no FMA.
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "builtin_ops.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace xnnrt {
namespace kernels {

using namespace tfl;  // NOLINT

void SetTensorToDynamic(TfLiteTensor* tensor) {
  if (tensor->allocation_type != kTfLiteDynamic) tensor->allocation_type = kTfLiteDynamic;
}
void SetTensorToPersistentRo(TfLiteTensor* tensor) {
  if (tensor->allocation_type != kTfLitePersistentRo) tensor->allocation_type = kTfLitePersistentRo;
}

namespace {

#define XNNRT_ENSURE(context, cond)                                                       \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      TF_LITE_KERNEL_LOG((context), "%s:%d %s was not true.", __FILE__, __LINE__, #cond); \
      return kTfLiteError;                                                                \
    }                                                                                     \
  } while (0)
#define XNNRT_ENSURE_EQ(context, a, b) XNNRT_ENSURE(context, (a) == (b))

inline TfLiteTensor* In(TfLiteContext* c, TfLiteNode* n, int i) { return &c->tensors[n->inputs->data[i]]; }
inline TfLiteTensor* Out(TfLiteContext* c, TfLiteNode* n, int i) { return &c->tensors[n->outputs->data[i]]; }
inline TfLiteStatus Resize(TfLiteContext* c, TfLiteTensor* t, TfLiteIntArray* dims) {
  return c->ResizeTensor(c, t, dims);
}
inline bool IsDynamicTensor(const TfLiteTensor* t) { return t->allocation_type == kTfLiteDynamic; }
inline bool HaveSameShapes(const TfLiteTensor* a, const TfLiteTensor* b) {
  return TfLiteIntArrayEqual(a->dims, b->dims);
}

TfLiteStatus Unsupported(TfLiteContext* c, const char* op, const TfLiteTensor* t) {
  TF_LITE_KERNEL_LOG(c,
                     "xnnrt: %s with %s input is not supported (not delegated to XNNPACK and "
                     "outside the op/type combinations xnnrt implements)",
                     op, TfLiteTypeGetName(t->type));
  return kTfLiteError;
}

// =================================================================================================
// DEQUANTIZE (tensorflow/lite/kernels/dequantize.cc), FLOAT16 -> FLOAT32 only.
// reference_ops::Dequantize for Eigen::half: static_cast<float>(half), an exact conversion; the
// FP16 library function below gives the same bits (also used by the delegate for fp16 weights).
inline float Fp16ToFp32(uint16_t h) {
  const uint32_t w = (uint32_t)h << 16;
  const uint32_t sign = w & UINT32_C(0x80000000);
  const uint32_t two_w = w + w;
  const uint32_t exp_offset = UINT32_C(0xE0) << 23;
  uint32_t bits = (two_w >> 4) + exp_offset;
  float normalized;
  std::memcpy(&normalized, &bits, 4);
  normalized *= 0x1.0p-112f;
  bits = (two_w >> 17) | (UINT32_C(126) << 23);
  float denormalized;
  std::memcpy(&denormalized, &bits, 4);
  denormalized -= 0.5f;
  uint32_t nb, db;
  std::memcpy(&nb, &normalized, 4);
  std::memcpy(&db, &denormalized, 4);
  const uint32_t result = sign | (two_w < (UINT32_C(1) << 27) ? db : nb);
  float f;
  std::memcpy(&f, &result, 4);
  return f;
}

TfLiteStatus DequantizePrepare(TfLiteContext* c, TfLiteNode* n) {
  XNNRT_ENSURE_EQ(c, NumInputs(n), 1);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  if (input->type != kTfLiteFloat16 || output->type != kTfLiteFloat32) return Unsupported(c, "DEQUANTIZE", input);
  if (IsConstantTensor(input)) SetTensorToPersistentRo(output);
  return Resize(c, output, TfLiteIntArrayCopy(input->dims));
}

TfLiteStatus DequantizeEval(TfLiteContext* c, TfLiteNode* n) {
  const TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  const uint16_t* src = GetTensorData<uint16_t>(input);
  float* dst = GetTensorData<float>(output);
  const int64_t count = NumElements(input);
  for (int64_t i = 0; i < count; ++i) dst[i] = Fp16ToFp32(src[i]);
  return kTfLiteOk;
}

// =================================================================================================
// GATHER (tensorflow/lite/kernels/gather.cc + reference/gather.h).
TfLiteStatus GatherPrepare(TfLiteContext* c, TfLiteNode* n) {
  XNNRT_ENSURE_EQ(c, NumInputs(n), 2);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  const auto* params = static_cast<const TfLiteGatherParams*>(n->builtin_data);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* positions = In(c, n, 1);
  TfLiteTensor* output = Out(c, n, 0);
  if (positions->type != kTfLiteInt32) return Unsupported(c, "GATHER positions", positions);
  if (input->type != kTfLiteFloat32 && input->type != kTfLiteInt32) return Unsupported(c, "GATHER", input);
  XNNRT_ENSURE_EQ(c, output->type, input->type);
  int axis = params->axis;
  if (axis < 0) axis += NumDimensions(input);
  XNNRT_ENSURE(c, 0 <= axis && axis < NumDimensions(input));
  int batch_dims = params->batch_dims;
  if (batch_dims < 0) batch_dims += NumDimensions(positions);
  XNNRT_ENSURE(c, batch_dims <= axis);
  XNNRT_ENSURE(c, 0 <= batch_dims && batch_dims < NumDimensions(input));
  XNNRT_ENSURE(c, batch_dims <= NumDimensions(positions));
  for (int i = 0; i < batch_dims; ++i) XNNRT_ENSURE_EQ(c, input->dims->data[i], positions->dims->data[i]);
  const int num_dimensions = NumDimensions(input) + NumDimensions(positions) - 1 - batch_dims;
  TfLiteIntArray* output_shape = TfLiteIntArrayCreate(num_dimensions);
  int output_index = 0;
  for (int i = 0; i < axis; ++i) output_shape->data[output_index++] = input->dims->data[i];
  for (int i = batch_dims; i < positions->dims->size; ++i)
    output_shape->data[output_index++] = positions->dims->data[i];
  for (int i = axis + 1; i < input->dims->size; ++i) output_shape->data[output_index++] = input->dims->data[i];
  if (IsConstantOrPersistentTensor(input) && IsConstantOrPersistentTensor(positions)) SetTensorToPersistentRo(output);
  return Resize(c, output, output_shape);
}

TfLiteStatus GatherEval(TfLiteContext* c, TfLiteNode* n) {
  const auto* params = static_cast<const TfLiteGatherParams*>(n->builtin_data);
  const TfLiteTensor* input = In(c, n, 0);
  const TfLiteTensor* coords = In(c, n, 1);
  TfLiteTensor* output = Out(c, n, 0);
  const size_t elem = TfLiteTypeGetSize(input->type);
  int axis = params->axis;
  if (axis < 0) axis += NumDimensions(input);
  int batch_dims = params->batch_dims;
  if (batch_dims < 0) batch_dims += NumDimensions(coords);
  const int axis_size = input->dims->data[axis];
  int batch_size = 1;
  for (int i = 0; i < batch_dims; ++i) batch_size *= input->dims->data[i];
  int outer_size = 1;
  for (int i = batch_dims; i < axis; ++i) outer_size *= input->dims->data[i];
  int inner_size = 1;
  for (int i = axis + 1; i < NumDimensions(input); ++i) inner_size *= input->dims->data[i];
  int coord_size = 1;
  for (int i = batch_dims; i < NumDimensions(coords); ++i) coord_size *= coords->dims->data[i];
  const int32_t* coords_data = GetTensorData<int32_t>(coords);
  const char* in = input->data.raw_const;
  char* out = output->data.raw;
  for (int batch = 0; batch < batch_size; ++batch) {
    for (int outer = 0; outer < outer_size; ++outer) {
      for (int i = 0; i < coord_size; ++i) {
        const int64_t coord = coords_data[batch * coord_size + i];
        if (coord < 0 || coord >= axis_size) {
          TF_LITE_KERNEL_LOG(c, "gather index out of bounds");
          return kTfLiteError;
        }
        const int64_t from_pos =
            (((static_cast<int64_t>(batch) * outer_size) + outer) * axis_size + coord) * inner_size;
        const int64_t to_pos = (((static_cast<int64_t>(batch) * outer_size) + outer) * coord_size + i) * inner_size;
        std::memcpy(out + Ix64(to_pos) * elem, in + Ix64(from_pos) * elem, elem * Ix(inner_size));
      }
    }
  }
  return kTfLiteOk;
}

// =================================================================================================
// PACK (tensorflow/lite/kernels/pack.cc + reference_ops::Pack).
TfLiteStatus PackPrepare(TfLiteContext* c, TfLiteNode* n) {
  auto* data = static_cast<TfLitePackParams*>(n->builtin_data);
  XNNRT_ENSURE_EQ(c, NumInputs(n), data->values_count);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  TfLiteTensor* input0 = In(c, n, 0);
  const int dimension_size = NumDimensions(input0) + 1;
  if (data->axis < 0) data->axis += dimension_size;
  XNNRT_ENSURE(c, NumDimensions(input0) >= data->axis);
  XNNRT_ENSURE(c, data->axis >= 0);
  if (input0->type != kTfLiteInt32 && input0->type != kTfLiteFloat32) return Unsupported(c, "PACK", input0);
  bool all_const = true;
  for (int i = 0; i < data->values_count; ++i) {
    TfLiteTensor* input = In(c, n, i);
    XNNRT_ENSURE(c, HaveSameShapes(input0, input));
    XNNRT_ENSURE_EQ(c, input0->type, input->type);
    all_const &= IsConstantOrPersistentTensor(input);
  }
  TfLiteIntArray* output_shape = TfLiteIntArrayCreate(dimension_size);
  int i = 0;
  for (int index = 0; index < dimension_size; ++index) {
    output_shape->data[index] = index == data->axis ? data->values_count : input0->dims->data[i++];
  }
  TfLiteTensor* output = Out(c, n, 0);
  XNNRT_ENSURE_EQ(c, output->type, input0->type);
  for (int k = 0; k < data->values_count; k++) {
    XNNRT_ENSURE_EQ(c, In(c, n, k)->params.zero_point, output->params.zero_point);
    XNNRT_ENSURE_EQ(c, In(c, n, k)->params.scale, output->params.scale);
  }
  (void)all_const;  // TFLite's PACK does not fold constants
  return Resize(c, output, output_shape);
}

TfLiteStatus PackEval(TfLiteContext* c, TfLiteNode* n) {
  const auto* data = static_cast<const TfLitePackParams*>(n->builtin_data);
  TfLiteTensor* output = Out(c, n, 0);
  const size_t elem = TfLiteTypeGetSize(output->type);
  const int dimensions = NumDimensions(output);
  int outer_size = 1;
  for (int i = 0; i < data->axis; ++i) outer_size *= output->dims->data[i];
  int copy_size = 1;
  for (int i = data->axis + 1; i < dimensions; ++i) copy_size *= output->dims->data[i];
  const int inputs_count = data->values_count;
  for (int i = 0; i < inputs_count; ++i) {
    const char* in = In(c, n, i)->data.raw_const;
    for (int k = 0; k < outer_size; k++) {
      std::memcpy(output->data.raw + Ix(k * inputs_count * copy_size + i * copy_size) * elem,
                  in + Ix(k * copy_size) * elem, Ix(copy_size) * elem);
    }
  }
  return kTfLiteOk;
}

// =================================================================================================
// TILE (tensorflow/lite/kernels/tile.cc), FLOAT32.
TfLiteStatus TileResizeOutput(TfLiteContext* c, TfLiteNode* n) {
  const TfLiteTensor* input = In(c, n, 0);
  const TfLiteTensor* multipliers = In(c, n, 1);
  const int num_dimensions = NumDimensions(input);
  XNNRT_ENSURE_EQ(c, NumElements(multipliers), num_dimensions);
  TfLiteIntArray* output_shape = TfLiteIntArrayCreate(num_dimensions);
  const int32_t* m = GetTensorData<int32_t>(multipliers);
  for (int i = 0; i < num_dimensions; ++i) output_shape->data[i] = input->dims->data[i] * m[i];
  return Resize(c, Out(c, n, 0), output_shape);
}

TfLiteStatus TilePrepare(TfLiteContext* c, TfLiteNode* n) {
  XNNRT_ENSURE_EQ(c, NumInputs(n), 2);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  XNNRT_ENSURE_EQ(c, input->type, output->type);
  TfLiteTensor* multipliers = In(c, n, 1);
  if (multipliers->type != kTfLiteInt32) return Unsupported(c, "TILE multipliers", multipliers);
  if (input->type != kTfLiteFloat32) return Unsupported(c, "TILE", input);
  if (IsConstantOrPersistentTensor(multipliers)) {
    if (IsConstantOrPersistentTensor(input)) SetTensorToPersistentRo(output);
    return TileResizeOutput(c, n);
  }
  SetTensorToDynamic(output);
  return kTfLiteOk;
}

// tile.cc CopyMultipleTimes / TileOneDimension (verbatim algorithm, float only).
void CopyMultipleTimes(const float* in_data, int32_t in_size, int32_t multiplier, float* out_data) {
  for (int32_t i = 0; i < multiplier; ++i) {
    const float* in_end = in_data + in_size;
    float* new_out_data = std::copy(in_data, in_end, out_data);
    in_data = out_data;
    out_data = new_out_data;
  }
}

std::pair<int, int> TileOneDimension(const TfLiteIntArray& in_dimensions, const float* in_data,
                                     const int32_t* multipliers, float* out_data, int dimension) {
  if (in_dimensions.size == 0) {
    *out_data = *in_data;
    return std::make_pair(0, 0);
  }
  const int dimension_size = in_dimensions.data[dimension];
  if (dimension == in_dimensions.size - 1) {
    CopyMultipleTimes(in_data, dimension_size, multipliers[dimension], out_data);
    return std::make_pair(dimension_size, dimension_size * static_cast<int>(multipliers[dimension]));
  }
  int total_stride_size = 0, total_tiled_stride_size = 0;
  const float* copy_from_data = in_data;
  float* copy_to_data = out_data;
  for (int i = 0; i < dimension_size; ++i) {
    int stride_size = 0, tiled_stride_size = 0;
    std::tie(stride_size, tiled_stride_size) =
        TileOneDimension(in_dimensions, copy_from_data, multipliers, copy_to_data, dimension + 1);
    copy_from_data += stride_size;
    copy_to_data += tiled_stride_size;
    total_stride_size += stride_size;
    total_tiled_stride_size += tiled_stride_size;
  }
  CopyMultipleTimes(out_data, total_tiled_stride_size, multipliers[dimension] - 1, out_data + total_tiled_stride_size);
  return std::make_pair(total_stride_size, static_cast<int>(total_tiled_stride_size * multipliers[dimension]));
}

TfLiteStatus TileEval(TfLiteContext* c, TfLiteNode* n) {
  if (IsDynamicTensor(Out(c, n, 0))) TF_LITE_ENSURE_STATUS(TileResizeOutput(c, n));
  const TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  if (NumElements(output) == 0) return kTfLiteOk;
  TileOneDimension(*input->dims, GetTensorData<float>(input), GetTensorData<int32_t>(In(c, n, 1)),
                   GetTensorData<float>(output), 0);
  return kTfLiteOk;
}

// =================================================================================================
// STRIDED_SLICE (tensorflow/lite/kernels/strided_slice.cc, internal/strided_slice_logic.h,
// internal/reference/strided_slice.h), verbatim logic.
struct StridedSliceParams {
  int8_t start_indices_count;
  int32_t start_indices[5];
  int8_t stop_indices_count;
  int32_t stop_indices[5];
  int8_t strides_count;
  int32_t strides[5];
  uint16_t begin_mask;
  uint16_t ellipsis_mask;
  uint16_t end_mask;
  uint16_t new_axis_mask;
  uint16_t shrink_axis_mask;
  bool offset;
};

struct Shape5 {  // RuntimeShape subset
  int size = 0;
  int dims[5] = {0, 0, 0, 0, 0};
  int Dims(int i) const { return dims[i]; }
};

inline int Clamp(const int v, const int lo, const int hi) {
  if (hi < v) return hi;
  if (v < lo) return lo;
  return v;
}

inline void StridedSlicePadIndices(StridedSliceParams* p, int dim_count) {
  const int pad_count = dim_count - p->start_indices_count;
  for (int i = p->start_indices_count - 1; i >= 0; --i) {
    p->strides[i + pad_count] = p->strides[i];
    p->start_indices[i + pad_count] = p->start_indices[i];
    p->stop_indices[i + pad_count] = p->stop_indices[i];
  }
  for (int i = 0; i < pad_count; ++i) {
    p->start_indices[i] = 0;
    p->stop_indices[i] = 1;
    p->strides[i] = 1;
  }
  p->shrink_axis_mask <<= pad_count;
  p->ellipsis_mask <<= pad_count;
  p->new_axis_mask <<= pad_count;
  p->begin_mask <<= pad_count;
  p->end_mask <<= pad_count;
  p->begin_mask |= (1 << pad_count) - 1;
  p->end_mask |= (1 << pad_count) - 1;
  p->start_indices_count = static_cast<int8_t>(dim_count);
  p->stop_indices_count = static_cast<int8_t>(dim_count);
  p->strides_count = static_cast<int8_t>(dim_count);
}

inline int StridedSliceStartForAxis(const StridedSliceParams& params, const Shape5& input_shape, int32_t axis) {
  const int32_t axis_size = input_shape.Dims(axis);
  int32_t start = params.start_indices[axis];
  const int32_t stride = params.strides[axis];
  const int32_t begin_mask = (params.begin_mask & 1 << axis);
  if (start < 0) start += axis_size;
  if (stride > 0) {
    start = Clamp(start, 0, axis_size);
  } else {
    start = Clamp(start, -1, axis_size - 1);
  }
  if (begin_mask) start = stride > 0 ? 0 : axis_size - 1;
  return start;
}

inline int StridedSliceEndForAxis(const StridedSliceParams& params, const Shape5& input_shape, int axis, int start) {
  const bool shrink_axis = params.shrink_axis_mask & (1 << axis);
  const int axis_size = input_shape.Dims(axis);
  if (shrink_axis) return start >= axis_size ? start : start + 1;
  int end = params.stop_indices[axis];
  if (params.offset) end += start;
  const int32_t stride = params.strides[axis];
  const int32_t end_mask = (params.end_mask & 1 << axis);
  if (end < 0) end += axis_size;
  if (stride > 0) {
    end = Clamp(end, 0, axis_size);
  } else {
    end = Clamp(end, -1, axis_size - 1);
  }
  if (end_mask) end = stride > 0 ? axis_size : -1;
  return end;
}

// strided_slice.cc BuildStridedSliceParams.
StridedSliceParams BuildStridedSliceParams(TfLiteContext* c, TfLiteNode* n, bool start_and_end_indices,
                                           Shape5* effective_shape) {
  const auto* p = static_cast<const TfLiteStridedSliceParams*>(n->builtin_data);
  const TfLiteTensor* input = In(c, n, 0);
  const TfLiteTensor* begin = In(c, n, 1);
  const TfLiteTensor* end = In(c, n, 2);
  const TfLiteTensor* strides = In(c, n, 3);
  const int input_dims = NumDimensions(input);
  StridedSliceParams op_params{};
  op_params.offset = p->offset;
  const int begin_count = begin->dims->data[0];
  int num_add_axis = 0;
  for (int i = 0; i < begin_count; ++i) {
    if (!((1 << i) & p->ellipsis_mask) && ((1 << i) & p->new_axis_mask)) num_add_axis++;
  }
  const int effective_dims = input_dims + num_add_axis;
  int effective_ellipsis_mask = 0, effective_new_axis_mask = 0;
  int ellipsis_start_idx = effective_dims, expanded_ellipsis = 0;
  for (int i = 0; i < effective_dims;) {
    if ((1 << i) & p->ellipsis_mask) {
      ellipsis_start_idx = i;
      int ellipsis_end_idx = std::max(i + 1, std::min(i + 1 + num_add_axis + input_dims - begin_count, effective_dims));
      expanded_ellipsis = ellipsis_end_idx - ellipsis_start_idx - 1;
      for (; i < ellipsis_end_idx; ++i) effective_ellipsis_mask |= (1 << i);
      continue;
    }
    if ((1 << (i - expanded_ellipsis)) & p->new_axis_mask) effective_new_axis_mask |= (1 << i);
    ++i;
  }
  const int32_t* begin_data = GetTensorData<int32_t>(begin);
  const int32_t* end_data = GetTensorData<int32_t>(end);
  const int32_t* strides_data = GetTensorData<int32_t>(strides);
  int added_ellipsis = 0, added_axises = 0;
  effective_shape->size = effective_dims;
  for (int i = 0; i < effective_dims; ++i) {
    if ((1 << i) & effective_ellipsis_mask) {
      added_ellipsis = std::max(0, i - ellipsis_start_idx);
      op_params.begin_mask |= (1 << i);
      op_params.end_mask |= (1 << i);
      op_params.strides[i] = 1;
      effective_shape->dims[i] = input->dims->data[i - added_axises];
    } else if ((1 << i) & effective_new_axis_mask) {
      op_params.start_indices[i] = 0;
      op_params.stop_indices[i] = 1;
      op_params.strides[i] = 1;
      effective_shape->dims[i] = 1;
      added_axises++;
    } else if (i >= begin_count + expanded_ellipsis) {
      op_params.start_indices[i] = 0;
      op_params.stop_indices[i] = 0;
      op_params.strides[i] = 1;
      op_params.begin_mask |= (1 << i);
      op_params.end_mask |= (1 << i);
      effective_shape->dims[i] = input->dims->data[i - added_axises];
    } else {
      const int orig_idx = i - added_ellipsis;
      if (start_and_end_indices) {
        op_params.start_indices[i] = begin_data[orig_idx];
        op_params.stop_indices[i] = end_data[orig_idx];
      }
      op_params.strides[i] = strides_data[orig_idx];
      if (p->begin_mask & (1 << orig_idx)) op_params.begin_mask |= (1 << i);
      if (p->end_mask & (1 << orig_idx)) op_params.end_mask |= (1 << i);
      if (p->shrink_axis_mask & (1 << orig_idx)) op_params.shrink_axis_mask |= (1 << i);
      effective_shape->dims[i] = input->dims->data[i - added_axises];
    }
  }
  op_params.start_indices_count = static_cast<int8_t>(effective_dims);
  op_params.stop_indices_count = static_cast<int8_t>(effective_dims);
  op_params.strides_count = static_cast<int8_t>(effective_dims);
  return op_params;
}

TfLiteStatus StridedSliceResizeOutput(TfLiteContext* c, TfLiteNode* n) {
  const auto* p = static_cast<const TfLiteStridedSliceParams*>(n->builtin_data);
  Shape5 effective_input_shape;
  StridedSliceParams op_params = BuildStridedSliceParams(c, n, !p->offset, &effective_input_shape);
  if (effective_input_shape.size > 5) {
    TF_LITE_KERNEL_LOG(c, "StridedSlice op only supports up to 5D output including added axis.");
    return kTfLiteError;
  }
  const int32_t* end_data = GetTensorData<int32_t>(In(c, n, 2));
  std::vector<int> output_shape_vector;
  for (int idx = effective_input_shape.size - 1; idx >= 0; --idx) {
    int32_t stride = op_params.strides[idx];
    if (stride == 0) {
      TF_LITE_KERNEL_LOG(c, "stride value has to be non-zero");
      return kTfLiteError;
    }
    int32_t dim_shape = 0;
    const bool shrink_axis = op_params.shrink_axis_mask & (1 << idx);
    if (shrink_axis) continue;
    if (op_params.offset) {
      dim_shape = end_data[idx];
    } else {
      int32_t begin = StridedSliceStartForAxis(op_params, effective_input_shape, idx);
      int32_t end = StridedSliceEndForAxis(op_params, effective_input_shape, idx, begin);
      dim_shape = end - begin;
    }
    dim_shape = static_cast<int32_t>(std::ceil(static_cast<float>(dim_shape) / static_cast<float>(stride)));
    dim_shape = dim_shape < 0 ? 0 : dim_shape;
    output_shape_vector.push_back(dim_shape);
  }
  TfLiteIntArray* output_shape = TfLiteIntArrayCreate(static_cast<int>(output_shape_vector.size()));
  std::reverse_copy(output_shape_vector.begin(), output_shape_vector.end(), output_shape->data);
  return Resize(c, Out(c, n, 0), output_shape);
}

TfLiteStatus StridedSlicePrepare(TfLiteContext* c, TfLiteNode* n) {
  XNNRT_ENSURE_EQ(c, NumInputs(n), 4);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  const auto* p = static_cast<const TfLiteStridedSliceParams*>(n->builtin_data);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* begin = In(c, n, 1);
  TfLiteTensor* end = In(c, n, 2);
  TfLiteTensor* strides = In(c, n, 3);
  TfLiteTensor* output = Out(c, n, 0);
  XNNRT_ENSURE_EQ(c, NumDimensions(begin), 1);
  XNNRT_ENSURE_EQ(c, NumDimensions(end), 1);
  XNNRT_ENSURE_EQ(c, NumDimensions(strides), 1);
  XNNRT_ENSURE_EQ(c, NumElements(begin), NumElements(end));
  XNNRT_ENSURE_EQ(c, input->type, output->type);
  XNNRT_ENSURE_EQ(c, begin->type, kTfLiteInt32);
  XNNRT_ENSURE_EQ(c, end->type, kTfLiteInt32);
  XNNRT_ENSURE_EQ(c, strides->type, kTfLiteInt32);
  XNNRT_ENSURE(c, NumDimensions(input) <= 5);
  if (input->type != kTfLiteFloat32 && input->type != kTfLiteInt32 && input->type != kTfLiteInt64)
    return Unsupported(c, "STRIDED_SLICE", input);
  bool output_shape_known = IsConstantOrPersistentTensor(strides);
  output_shape_known &= p->offset || (IsConstantOrPersistentTensor(begin) && IsConstantOrPersistentTensor(end));
  if (!output_shape_known) {
    SetTensorToDynamic(output);
    return kTfLiteOk;
  }
  if (IsConstantOrPersistentTensor(input) && IsConstantOrPersistentTensor(begin) && IsConstantOrPersistentTensor(end)) {
    SetTensorToPersistentRo(output);
  }
  return StridedSliceResizeOutput(c, n);
}

TfLiteStatus StridedSliceEval(TfLiteContext* c, TfLiteNode* n) {
  TfLiteTensor* output = Out(c, n, 0);
  if (IsDynamicTensor(output)) TF_LITE_ENSURE_STATUS(StridedSliceResizeOutput(c, n));
  Shape5 effective_input_shape;
  StridedSliceParams params = BuildStridedSliceParams(c, n, true, &effective_input_shape);
  // reference_ops::StridedSlice with SequentialTensorWriter.
  const TfLiteTensor* input = In(c, n, 0);
  const size_t elem = TfLiteTypeGetSize(input->type);
  Shape5 input_shape;  // RuntimeShape::ExtendedShape(5, effective_input_shape)
  input_shape.size = 5;
  const int pad = 5 - effective_input_shape.size;
  for (int i = 0; i < 5; ++i) input_shape.dims[i] = i < pad ? 1 : effective_input_shape.dims[i - pad];
  StridedSlicePadIndices(&params, 5);
  int start[5], stop[5];
  for (int a = 0; a < 5; ++a) {
    start[a] = StridedSliceStartForAxis(params, input_shape, a);
    stop[a] = StridedSliceEndForAxis(params, input_shape, a, start[a]);
  }
  auto lc = [](int e, int stride, int index) { return stride < 0 ? index > e : index < e; };
  const int* shape = input_shape.dims;
  const int* stride = params.strides;
  const bool inner_stride_is_1 = params.strides[4] == 1;
  const char* in = input->data.raw_const;
  char* out = output->data.raw;
  for (int o0 = start[0]; lc(stop[0], stride[0], o0); o0 += stride[0]) {
    for (int o1 = start[1]; lc(stop[1], stride[1], o1); o1 += stride[1]) {
      for (int o2 = start[2]; lc(stop[2], stride[2], o2); o2 += stride[2]) {
        for (int o3 = start[3]; lc(stop[3], stride[3], o3); o3 += stride[3]) {
          const int base = o3 * shape[4] + o2 * shape[3] * shape[4] + o1 * shape[2] * shape[3] * shape[4] +
                           o0 * shape[1] * shape[2] * shape[3] * shape[4];
          if (inner_stride_is_1) {
            const int len = stop[4] - start[4];
            if (len > 0) {
              std::memcpy(out, in + Ix(start[4] + base) * elem, Ix(len) * elem);
              out += Ix(len) * elem;
            }
          } else {
            for (int o4 = start[4]; lc(stop[4], stride[4], o4); o4 += stride[4]) {
              std::memcpy(out, in + Ix(o4 + base) * elem, elem);
              out += elem;
            }
          }
        }
      }
    }
  }
  return kTfLiteOk;
}

// =================================================================================================
// SHAPE (tensorflow/lite/kernels/shape.cc): output is persistent, filled at prepare.
TfLiteStatus ShapeFill(TfLiteContext* c, TfLiteNode* n) {
  const TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  for (int i = 0; i < NumDimensions(input); ++i) {
    if (output->type == kTfLiteInt32) {
      output->data.i32[i] = input->dims->data[i];
    } else {
      output->data.i64[i] = input->dims->data[i];
    }
  }
  return kTfLiteOk;
}

TfLiteStatus ShapePrepare(TfLiteContext* c, TfLiteNode* n) {
  XNNRT_ENSURE_EQ(c, NumInputs(n), 1);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  const auto* params = static_cast<const TfLiteShapeParams*>(n->builtin_data);
  if (params->out_type != kTfLiteInt32 && params->out_type != kTfLiteInt64) {
    TF_LITE_KERNEL_LOG(c, "Unknown shape output data type: %d", params->out_type);
    return kTfLiteError;
  }
  output->type = params->out_type;
  SetTensorToPersistentRo(output);
  TfLiteIntArray* output_size = TfLiteIntArrayCreate(1);
  output_size->data[0] = NumDimensions(input);
  TF_LITE_ENSURE_STATUS(Resize(c, output, output_size));
  return ShapeFill(c, n);
}

// =================================================================================================
// CAST (tensorflow/lite/kernels/cast.cc), INT64 -> INT32 only: static_cast per element.
TfLiteStatus CastPrepare(TfLiteContext* c, TfLiteNode* n) {
  XNNRT_ENSURE_EQ(c, NumInputs(n), 1);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  if (input->type != kTfLiteInt64 || output->type != kTfLiteInt32) return Unsupported(c, "CAST", input);
  if (IsConstantOrPersistentTensor(input)) SetTensorToPersistentRo(output);
  return Resize(c, output, TfLiteIntArrayCopy(input->dims));
}

TfLiteStatus CastEval(TfLiteContext* c, TfLiteNode* n) {
  const TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  const int64_t count = NumElements(input);
  for (int64_t i = 0; i < count; ++i) output->data.i32[i] = static_cast<int32_t>(input->data.i64[i]);
  return kTfLiteOk;
}

// =================================================================================================
// RESHAPE (tensorflow/lite/kernels/reshape.cc).
struct ReshapeOpData {
  bool output_shape_known = true;
};

TfLiteIntArray* ReshapeGetOutputShape(TfLiteContext* c, TfLiteNode* n) {
  if (NumInputs(n) == 2) {
    const TfLiteTensor* shape = In(c, n, 1);
    if (shape->dims->size == 1 && shape->type == kTfLiteInt32) {  // ShapeIsVector
      TfLiteIntArray* output_shape = TfLiteIntArrayCreate(shape->dims->data[0]);
      for (int i = 0; i < output_shape->size; ++i) output_shape->data[i] = shape->data.i32[i];
      return output_shape;
    }
  }
  const auto* params = static_cast<const TfLiteReshapeParams*>(n->builtin_data);
  int num_dimensions = params->num_dimensions;
  if (num_dimensions == 1 && params->shape[0] == 0) num_dimensions = 0;
  TfLiteIntArray* output_shape = TfLiteIntArrayCreate(num_dimensions);
  for (int i = 0; i < num_dimensions; ++i) output_shape->data[i] = params->shape[i];
  return output_shape;
}

TfLiteStatus ReshapeResizeOutput(TfLiteContext* c, TfLiteNode* n) {
  IntArrayUniquePtr output_shape(ReshapeGetOutputShape(c, n));
  const TfLiteTensor* input = In(c, n, 0);
  int64_t non_zero_num_input_elements = 1, num_input_elements = 1;
  for (int i = 0; i < NumDimensions(input); ++i) {
    const int value = input->dims->data[i];
    num_input_elements *= value;
    if (value != 0) non_zero_num_input_elements *= value;
  }
  int64_t non_zero_num_output_elements = 1, num_output_elements = 1;
  int stretch_dim = -1;
  for (int i = 0; i < output_shape->size; ++i) {
    const int value = output_shape->data[i];
    if (value == -1) {
      XNNRT_ENSURE_EQ(c, stretch_dim, -1);
      stretch_dim = i;
      continue;
    } else if (value != 0) {
      non_zero_num_output_elements *= value;
    }
    num_output_elements *= value;
  }
  if (stretch_dim != -1) {
    if (num_input_elements == 0 && num_output_elements != 0) {
      output_shape->data[stretch_dim] = 0;
    } else {
      output_shape->data[stretch_dim] = static_cast<int>(non_zero_num_input_elements / non_zero_num_output_elements);
    }
    num_output_elements *= output_shape->data[stretch_dim];
  }
  XNNRT_ENSURE_EQ(c, num_input_elements, num_output_elements);
  return Resize(c, Out(c, n, 0), output_shape.release());
}

TfLiteStatus ReshapePrepare(TfLiteContext* c, TfLiteNode* n) {
  XNNRT_ENSURE(c, NumInputs(n) == 1 || NumInputs(n) == 2);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  auto* op_data = static_cast<ReshapeOpData*>(n->user_data);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  if (input->type != kTfLiteFloat32 && input->type != kTfLiteInt8) return Unsupported(c, "RESHAPE", input);
  XNNRT_ENSURE_EQ(c, input->type, output->type);
  if (NumInputs(n) == 1 || IsConstantOrPersistentTensor(In(c, n, 1))) {
    op_data->output_shape_known = true;
    if (IsConstantOrPersistentTensor(input)) SetTensorToPersistentRo(output);
    return ReshapeResizeOutput(c, n);
  }
  op_data->output_shape_known = false;
  return kTfLiteOutputShapeNotKnown;
}

TfLiteStatus ReshapeEval(TfLiteContext* c, TfLiteNode* n) {
  auto* op_data = static_cast<ReshapeOpData*>(n->user_data);
  if (!op_data->output_shape_known) {
    SetTensorToDynamic(Out(c, n, 0));
    TF_LITE_ENSURE_STATUS(ReshapeResizeOutput(c, n));
  }
  const TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* output = Out(c, n, 0);
  if (output->data.raw != input->data.raw_const) std::memcpy(output->data.raw, input->data.raw_const, input->bytes);
  return kTfLiteOk;
}

// =================================================================================================
// CONCATENATION (tensorflow/lite/kernels/concatenation.cc + reference/concatenation.h).
TfLiteStatus ConcatenationPrepare(TfLiteContext* c, TfLiteNode* n) {
  const auto* params = static_cast<const TfLiteConcatenationParams*>(n->builtin_data);
  int axis = params->axis;
  const int num_inputs = NumInputs(n);
  TfLiteTensor* t0 = In(c, n, 0);
  const TfLiteType input_type = t0->type;
  if (t0->dims->size == 0) {
    TF_LITE_KERNEL_LOG(c, "xnnrt: CONCATENATION of 0-d tensors is not supported");
    return kTfLiteError;
  }
  if (axis < 0) axis += t0->dims->size;
  XNNRT_ENSURE(c, axis >= 0);
  XNNRT_ENSURE(c, axis < t0->dims->size);
  XNNRT_ENSURE_EQ(c, params->activation, kTfLiteActNone);
  if (input_type != kTfLiteFloat32 && input_type != kTfLiteInt32 && input_type != kTfLiteInt64 &&
      input_type != kTfLiteInt8)
    return Unsupported(c, "CONCATENATION", t0);
  TfLiteTensor* output = Out(c, n, 0);
  XNNRT_ENSURE_EQ(c, output->type, input_type);
  bool all_inputs_at_prepare = true;
  int sum_axis = t0->dims->data[axis];
  for (int i = 0; i < num_inputs; ++i) {
    TfLiteTensor* t = In(c, n, i);
    if (!IsConstantOrPersistentTensor(t)) all_inputs_at_prepare = false;
    if (input_type == kTfLiteInt8 &&
        (t->params.scale != output->params.scale || t->params.zero_point != output->params.zero_point)) {
      // TFLite requantizes here (ConcatenationWithScaling); not needed by the supported models.
      TF_LITE_KERNEL_LOG(c, "xnnrt: INT8 CONCATENATION with rescaling is not supported");
      return kTfLiteError;
    }
    if (i == 0) continue;
    XNNRT_ENSURE_EQ(c, t->dims->size, t0->dims->size);
    XNNRT_ENSURE_EQ(c, t->type, input_type);
    for (int d = 0; d < t0->dims->size; ++d) {
      if (d == axis) {
        XNNRT_ENSURE(c, t->dims->data[axis] >= 0);
        sum_axis += t->dims->data[axis];
      } else {
        XNNRT_ENSURE_EQ(c, t->dims->data[d], t0->dims->data[d]);
      }
    }
  }
  TfLiteIntArray* output_size = TfLiteIntArrayCreate(t0->dims->size);
  for (int d = 0; d < t0->dims->size; ++d) output_size->data[d] = (d == axis) ? sum_axis : t0->dims->data[d];
  if (all_inputs_at_prepare) SetTensorToPersistentRo(output);
  return Resize(c, output, output_size);
}

TfLiteStatus ConcatenationEval(TfLiteContext* c, TfLiteNode* n) {
  const auto* params = static_cast<const TfLiteConcatenationParams*>(n->builtin_data);
  TfLiteTensor* output = Out(c, n, 0);
  int axis = params->axis;
  if (axis < 0) axis += output->dims->size;
  const size_t elem = TfLiteTypeGetSize(output->type);
  int64_t outer_size = 1;
  for (int i = 0; i < axis; ++i) outer_size *= output->dims->data[i];
  int64_t base_inner_size = 1;
  for (int i = axis + 1; i < output->dims->size; ++i) base_inner_size *= output->dims->data[i];
  char* output_ptr = output->data.raw;
  for (int64_t k = 0; k < outer_size; k++) {
    for (int i = 0; i < NumInputs(n); ++i) {
      const TfLiteTensor* t = In(c, n, i);
      const int64_t copy_size = t->dims->data[axis] * base_inner_size;
      std::memcpy(output_ptr, t->data.raw_const + Ix64(k * copy_size) * elem, Ix64(copy_size) * elem);
      output_ptr += Ix64(copy_size) * elem;
    }
  }
  return kTfLiteOk;
}

// =================================================================================================
// EXPAND_DIMS (tensorflow/lite/kernels/expand_dims.cc).
TfLiteStatus ExpandDimsResize(TfLiteContext* c, TfLiteNode* n) {
  const TfLiteTensor* input = In(c, n, 0);
  const TfLiteTensor* axis_t = In(c, n, 1);
  XNNRT_ENSURE_EQ(c, NumElements(axis_t), 1);
  int axis = axis_t->data.i32[0];
  const TfLiteIntArray& input_dims = *input->dims;
  if (axis < 0) axis = input_dims.size + 1 + axis;
  XNNRT_ENSURE(c, axis <= input_dims.size);
  XNNRT_ENSURE(c, axis >= 0);
  TfLiteIntArray* output_dims = TfLiteIntArrayCreate(input_dims.size + 1);
  for (int i = 0; i < output_dims->size; ++i) {
    if (i < axis) {
      output_dims->data[i] = input_dims.data[i];
    } else if (i == axis) {
      output_dims->data[i] = 1;
    } else {
      output_dims->data[i] = input_dims.data[i - 1];
    }
  }
  return Resize(c, Out(c, n, 0), output_dims);
}

TfLiteStatus ExpandDimsPrepare(TfLiteContext* c, TfLiteNode* n) {
  XNNRT_ENSURE_EQ(c, NumInputs(n), 2);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* axis = In(c, n, 1);
  TfLiteTensor* output = Out(c, n, 0);
  if (input->type != kTfLiteFloat32) return Unsupported(c, "EXPAND_DIMS", input);
  if (axis->type != kTfLiteInt32) return Unsupported(c, "EXPAND_DIMS axis", axis);
  output->type = input->type;
  if (IsConstantOrPersistentTensor(axis)) {
    if (IsConstantOrPersistentTensor(input)) SetTensorToPersistentRo(output);
    return ExpandDimsResize(c, n);
  }
  SetTensorToDynamic(output);
  return kTfLiteOk;
}

TfLiteStatus ExpandDimsEval(TfLiteContext* c, TfLiteNode* n) {
  TfLiteTensor* output = Out(c, n, 0);
  if (IsDynamicTensor(output)) TF_LITE_ENSURE_STATUS(ExpandDimsResize(c, n));
  const TfLiteTensor* input = In(c, n, 0);
  std::memcpy(output->data.raw, input->data.raw_const, input->bytes);
  return kTfLiteOk;
}

// =================================================================================================
// REDUCE_PROD (tensorflow/lite/kernels/reduce.cc), INT32 only (integer product, exact; the
// multiplication wraps modulo 2^32 like the int arithmetic of the WASM build).
TfLiteStatus ReduceGetOutputShape(TfLiteContext* c, TfLiteNode* n, TfLiteIntArray** output_shape) {
  const auto* params = static_cast<const TfLiteReducerParams*>(n->builtin_data);
  const TfLiteTensor* input = In(c, n, 0);
  const TfLiteTensor* axis_t = In(c, n, 1);
  const size_t num_axis = Ix64(NumElements(axis_t));
  const TfLiteIntArray* input_dims = input->dims;
  const int input_num_dims = NumDimensions(input);
  if (input_num_dims == 0) {
    *output_shape = TfLiteIntArrayCreate(0);
    return kTfLiteOk;
  }
  const int* axis = GetTensorData<int>(axis_t);
  if (params->keep_dims) {
    TfLiteIntArray* output_dims = TfLiteIntArrayCreate(input_num_dims);
    for (int idx = 0; idx < input_num_dims; ++idx) {
      bool is_axis = false;
      for (size_t axis_idx = 0; axis_idx < num_axis; ++axis_idx) {
        if (axis[axis_idx] == idx || axis[axis_idx] + input_num_dims == idx) {
          is_axis = true;
          break;
        }
      }
      output_dims->data[idx] = is_axis ? 1 : input_dims->data[idx];
    }
    *output_shape = output_dims;
    return kTfLiteOk;
  }
  int num_reduce_axis = static_cast<int>(num_axis);
  for (size_t i = 0; i < num_axis; ++i) {
    int current = axis[i];
    if (current < 0) current += input_num_dims;
    XNNRT_ENSURE(c, current >= 0 && current < input_num_dims);
    for (size_t j = 0; j < i; ++j) {
      int previous = axis[j];
      if (previous < 0) previous += input_num_dims;
      if (current == previous) {
        --num_reduce_axis;
        break;
      }
    }
  }
  TfLiteIntArray* output_dims = TfLiteIntArrayCreate(input_num_dims - num_reduce_axis);
  int num_skip_axis = 0;
  for (int idx = 0; idx < input_num_dims; ++idx) {
    bool is_axis = false;
    for (size_t axis_idx = 0; axis_idx < num_axis; ++axis_idx) {
      if (axis[axis_idx] == idx || axis[axis_idx] + input_num_dims == idx) {
        ++num_skip_axis;
        is_axis = true;
        break;
      }
    }
    if (!is_axis) output_dims->data[idx - num_skip_axis] = input_dims->data[idx];
  }
  *output_shape = output_dims;
  return kTfLiteOk;
}

TfLiteStatus ReduceProdResize(TfLiteContext* c, TfLiteNode* n) {
  TfLiteIntArray* output_dims = nullptr;
  TF_LITE_ENSURE_STATUS(ReduceGetOutputShape(c, n, &output_dims));
  return Resize(c, Out(c, n, 0), output_dims);
}

TfLiteStatus ReduceProdPrepare(TfLiteContext* c, TfLiteNode* n) {
  XNNRT_ENSURE_EQ(c, NumInputs(n), 2);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* axis = In(c, n, 1);
  TfLiteTensor* output = Out(c, n, 0);
  if (input->type != kTfLiteInt32) return Unsupported(c, "REDUCE_PROD", input);
  if (axis->type != kTfLiteInt32) return Unsupported(c, "REDUCE_PROD axis", axis);
  XNNRT_ENSURE_EQ(c, output->type, input->type);
  if (!IsConstantOrPersistentTensor(axis)) {
    SetTensorToDynamic(output);
    return kTfLiteOk;
  }
  if (IsConstantOrPersistentTensor(input)) SetTensorToPersistentRo(output);
  return ReduceProdResize(c, n);
}

TfLiteStatus ReduceProdEval(TfLiteContext* c, TfLiteNode* n) {
  TfLiteTensor* output = Out(c, n, 0);
  if (IsDynamicTensor(output)) TF_LITE_ENSURE_STATUS(ReduceProdResize(c, n));
  const TfLiteTensor* input = In(c, n, 0);
  const TfLiteTensor* axis_t = In(c, n, 1);
  const int rank = NumDimensions(input);
  std::vector<bool> reduced(Ix(rank), false);
  for (int64_t i = 0; i < NumElements(axis_t); ++i) {
    int a = axis_t->data.i32[i];
    if (a < 0) a += rank;
    if (a >= 0 && a < rank) reduced[Ix(a)] = true;
  }
  const int64_t out_count = NumElements(output);
  uint32_t* out = reinterpret_cast<uint32_t*>(output->data.i32);
  for (int64_t i = 0; i < out_count; ++i) out[i] = 1;
  // Output index = row-major index over the non-reduced dimensions (keep_dims or not).
  std::vector<int> idx(Ix(rank), 0);
  const int64_t in_count = NumElements(input);
  const uint32_t* in = reinterpret_cast<const uint32_t*>(input->data.i32);
  for (int64_t i = 0; i < in_count; ++i) {
    int64_t o = 0;
    for (int d = 0; d < rank; ++d)
      if (!reduced[Ix(d)]) o = o * input->dims->data[d] + idx[Ix(d)];
    out[o] = in[i] * out[o];
    for (int d = rank - 1; d >= 0; --d) {
      if (++idx[Ix(d)] < input->dims->data[d]) break;
      idx[Ix(d)] = 0;
    }
  }
  return kTfLiteOk;
}

// =================================================================================================
// DEPTHWISE_CONV_2D, hybrid only (FLOAT32 input/output, INT8 per-channel filter, FLOAT32 bias):
// tensorflow/lite/kernels/depthwise_conv.cc EvalHybridPerChannel<kGenericOptimized> as selected
// by Register_DEPTHWISE_CONV_2D() without USE_NEON, i.e.
//   tensor_utils::AsymmetricQuantizeFloats -> PortableAsymmetricQuantizeFloats
//     (kernels/internal/reference/portable_tensor_utils.cc; no NEON/SSSE3 in WASM)
//   optimized_integer_ops::DepthwiseConvHybridPerChannel (optimized/integer_ops/
//     depthwise_conv_hybrid.h) with one thread (the interpreter runs with SetNumThreads(1)),
//     not __aarch64__ (no 3x3 fast kernel), not USE_NEON:
//     DepthwiseConvHybridGeneral -> DoDepthwiseConvHybridGeneral with
//     QuantizedDepthwiseConvAccumRowGeneric (optimized/integer_ops/depthwise_conv.h) and the
//     scalar float output loop.
// Integer accumulation is exact; the float steps are reproduced in the same order:
//   scale/offset computed in double, then  q = clamp(int(round(offset + x * (1.0f / scale))))
//   out = ((float)acc * input_scale) * channel_scale;  out += bias;  out = clamp(out).
struct DwHybridOpData {
  TfLitePaddingValues padding{};
  std::vector<int8_t> input_quantized;
  std::vector<float> scaling_factors;
  std::vector<int32_t> input_offsets;
  std::vector<int32_t> acc_buffer;  // accumulators of one block of output pixels (see Eval)
};

// Accumulator capacity of DoDepthwiseConvHybridGeneralStatic (int32 values).
constexpr int kDwStaticAccBufferMaxSize = 2048;

void PortableAsymmetricQuantizeFloats(const float* values, const int size, int8_t* quantized_values,
                                      float* scaling_factor, int32_t* offset) {
  const int32_t kMinScale = -128;
  const int32_t kMaxScale = 127;
  const double qmin_double = kMinScale;
  const double qmax_double = kMaxScale;
  const auto minmax = std::minmax_element(values, values + size);
  const double rmin = static_cast<double>(std::min(0.0f, *minmax.first));
  const double rmax = static_cast<double>(std::max(0.0f, *minmax.second));
  if (rmin == rmax) {
    std::memset(quantized_values, 0, Ix(size) * sizeof(int8_t));
    *scaling_factor = 1;
    *offset = 0;
    return;
  } else {
    double scale = (rmax - rmin) / (qmax_double - qmin_double);
    const double zero_point_from_min = qmin_double - rmin / scale;
    const double zero_point_from_max = qmax_double - rmax / scale;
    const double zero_point_from_min_error = std::abs(qmin_double) + std::abs(rmin / scale);
    const double zero_point_from_max_error = std::abs(qmax_double) + std::abs(rmax / scale);
    const double zero_point_double =
        zero_point_from_min_error < zero_point_from_max_error ? zero_point_from_min : zero_point_from_max;
    // xnnrt: int32_t instead of TFLite's int8_t (same values: the rounded value lies in
    // (qmin, qmax) = (-128, 127)), so no signed char -> int conversion follows.
    int32_t nudged_zero_point = 0;
    if (zero_point_double <= qmin_double) {
      nudged_zero_point = kMinScale;
    } else if (zero_point_double >= qmax_double) {
      nudged_zero_point = kMaxScale;
    } else {
      nudged_zero_point = static_cast<int32_t>(::round(zero_point_double));
    }
    *scaling_factor = static_cast<float>(scale);
    *offset = nudged_zero_point;
  }
  const float scaling_factor_inv = 1.0f / *scaling_factor;
  for (int i = 0; i < size; ++i) {
    const int32_t quantized_value =
        static_cast<int32_t>(std::round(static_cast<float>(*offset) + values[i] * scaling_factor_inv));
    quantized_values[i] = static_cast<int8_t>(std::min(kMaxScale, std::max(kMinScale, quantized_value)));
  }
}

inline void QuantizedDepthwiseConvAccumRowGeneric(int stride, int dilation_factor, int input_depth, int input_width,
                                                  const int8_t* input_data, int16_t input_offset, int pad_width,
                                                  int depth_multiplier, int filter_width, const int8_t* filter_data,
                                                  int out_x_buffer_start, int out_x_buffer_end, int output_depth,
                                                  int32_t* acc_buffer) {
  const int8_t* filter_base_ptr = filter_data;
  for (int filter_x = 0; filter_x < filter_width; ++filter_x) {
    const int out_x_loop_start =
        std::max(out_x_buffer_start, (pad_width - dilation_factor * filter_x + stride - 1) / stride);
    const int out_x_loop_end =
        std::min(out_x_buffer_end, (pad_width + input_width - dilation_factor * filter_x + stride - 1) / stride);
    int32_t* acc_buffer_ptr = acc_buffer + (out_x_loop_start - out_x_buffer_start) * output_depth;
    const int in_x_origin = (out_x_loop_start * stride) - pad_width + dilation_factor * filter_x;
    const int8_t* input_ptr = input_data + in_x_origin * input_depth;
    const int input_ptr_increment = (stride - 1) * input_depth;
    for (int out_x = out_x_loop_start; out_x < out_x_loop_end; out_x++) {
      const int8_t* filter_ptr = filter_base_ptr;
      for (int ic = 0; ic < input_depth; ++ic) {
        const int16_t input_val = *input_ptr++ + input_offset;
        for (int m = 0; m < depth_multiplier; m++) {
          // Sign extension of the int8 filter value is intended (as in TFLite).
          // NOLINTNEXTLINE(bugprone-signed-char-misuse)
          const int16_t filter_val = static_cast<int16_t>(*filter_ptr++);
          *acc_buffer_ptr++ += static_cast<int32_t>(filter_val) * input_val;
        }
      }
      input_ptr += input_ptr_increment;
    }
    filter_base_ptr += output_depth;
  }
}

// xnnrt: QuantizedDepthwiseConvAccumRowGeneric for depth_multiplier == 1 (the depthwise
// convolutions of the supported models). Same products and sums per accumulator as the generic
// row function (integer arithmetic, so the result does not depend on the order), written as one
// contiguous loop over the channels so that the compiler vectorizes it; TFLite's NEON build gets
// the same effect from its TFMINI_USE_DEPTHWISECONV_KERNEL specializations.
inline void QuantizedDepthwiseConvAccumRowDepthMultiplier1(int stride, int dilation_factor, int input_depth,
                                                           int input_width, const int8_t* input_data,
                                                           int16_t input_offset, int pad_width, int filter_width,
                                                           const int8_t* filter_data, int out_x_buffer_start,
                                                           int out_x_buffer_end, int32_t* acc_buffer) {
  const int output_depth = input_depth;
  const int8_t* filter_base_ptr = filter_data;
  for (int filter_x = 0; filter_x < filter_width; ++filter_x) {
    const int out_x_loop_start =
        std::max(out_x_buffer_start, (pad_width - dilation_factor * filter_x + stride - 1) / stride);
    const int out_x_loop_end =
        std::min(out_x_buffer_end, (pad_width + input_width - dilation_factor * filter_x + stride - 1) / stride);
    int32_t* acc_buffer_ptr = acc_buffer + (out_x_loop_start - out_x_buffer_start) * output_depth;
    const int in_x_origin = (out_x_loop_start * stride) - pad_width + dilation_factor * filter_x;
    const int8_t* input_ptr = input_data + in_x_origin * input_depth;
    for (int out_x = out_x_loop_start; out_x < out_x_loop_end; out_x++) {
      for (int ic = 0; ic < input_depth; ++ic) {
        const int16_t input_val = static_cast<int16_t>(input_ptr[ic] + input_offset);
        // NOLINTNEXTLINE(bugprone-signed-char-misuse): sign extension of the int8 filter value
        const int16_t filter_val = static_cast<int16_t>(filter_base_ptr[ic]);
        acc_buffer_ptr[ic] += static_cast<int32_t>(filter_val) * input_val;
      }
      acc_buffer_ptr += output_depth;
      input_ptr += stride * input_depth;
    }
    filter_base_ptr += output_depth;
  }
}

void* DwInit() { return new DwHybridOpData; }
void DwFree(void* p) { delete static_cast<DwHybridOpData*>(p); }

TfLiteStatus DepthwiseConvPrepare(TfLiteContext* c, TfLiteNode* n) {
  auto* params = static_cast<const TfLiteDepthwiseConvParams*>(n->builtin_data);
  auto* data = static_cast<DwHybridOpData*>(n->user_data);
  const bool has_bias = NumInputs(n) == 3;
  XNNRT_ENSURE(c, has_bias || NumInputs(n) == 2);
  TfLiteTensor* input = In(c, n, 0);
  TfLiteTensor* filter = In(c, n, 1);
  XNNRT_ENSURE_EQ(c, NumOutputs(n), 1);
  TfLiteTensor* output = Out(c, n, 0);
  if (!(input->type == kTfLiteFloat32 && filter->type == kTfLiteInt8)) {
    // Float and INT8 depthwise convolutions are always delegated to XNNPACK.
    TF_LITE_KERNEL_LOG(c, "xnnrt: DEPTHWISE_CONV_2D %s x %s is only supported through XNNPACK",
                       TfLiteTypeGetName(input->type), TfLiteTypeGetName(filter->type));
    return kTfLiteError;
  }
  XNNRT_ENSURE(c, has_bias);  // xnnrt: bias required (present in the supported models)
  TfLiteTensor* bias = In(c, n, 2);
  XNNRT_ENSURE_EQ(c, NumDimensions(input), 4);
  XNNRT_ENSURE_EQ(c, NumDimensions(filter), 4);
  XNNRT_ENSURE(c, params->dilation_height_factor > 0);
  XNNRT_ENSURE(c, params->dilation_width_factor > 0);
  XNNRT_ENSURE(c, params->stride_width <= 0xFFFF);
  XNNRT_ENSURE(c, params->stride_width > 0);
  XNNRT_ENSURE(c, params->stride_height <= 0xFFFF);
  XNNRT_ENSURE(c, params->stride_height > 0);
  XNNRT_ENSURE_EQ(c, output->type, kTfLiteFloat32);
  XNNRT_ENSURE_EQ(c, SizeOfDimension(filter, 0), 1);
  XNNRT_ENSURE_EQ(c, bias->type, kTfLiteFloat32);
  XNNRT_ENSURE_EQ(c, NumDimensions(bias), 1);
  XNNRT_ENSURE_EQ(c, SizeOfDimension(filter, 3), SizeOfDimension(bias, 0));
  const int channels_out = SizeOfDimension(filter, 3);
  XNNRT_ENSURE_EQ(c, SizeOfDimension(input, 3) * params->depth_multiplier, channels_out);
  const int width = SizeOfDimension(input, 2);
  const int height = SizeOfDimension(input, 1);
  const int filter_width = SizeOfDimension(filter, 2);
  const int filter_height = SizeOfDimension(filter, 1);
  const int batches = SizeOfDimension(input, 0);
  int out_width, out_height;
  data->padding = ComputePaddingHeightWidth(params->stride_height, params->stride_width, params->dilation_height_factor,
                                            params->dilation_width_factor, height, width, filter_height, filter_width,
                                            params->padding, &out_height, &out_width);
  XNNRT_ENSURE(c, filter->quantization.type == kTfLiteAffineQuantization);
  const auto* affine = static_cast<const TfLiteAffineQuantization*>(filter->quantization.params);
  XNNRT_ENSURE(c, affine && affine->scale);
  XNNRT_ENSURE_EQ(c, affine->scale->size, filter->dims->data[affine->quantized_dimension]);
  data->input_quantized.resize(Ix64(NumElements(input)));
  data->scaling_factors.resize(Ix(batches));
  data->input_offsets.resize(Ix(batches));
  data->acc_buffer.resize(Ix(std::max(kDwStaticAccBufferMaxSize, channels_out)));
  TfLiteIntArray* output_size = TfLiteIntArrayCreate(4);
  output_size->data[0] = batches;
  output_size->data[1] = out_height;
  output_size->data[2] = out_width;
  output_size->data[3] = channels_out;
  return Resize(c, output, output_size);
}

TfLiteStatus DepthwiseConvEval(TfLiteContext* c, TfLiteNode* n) {
  auto* params = static_cast<const TfLiteDepthwiseConvParams*>(n->builtin_data);
  auto* data = static_cast<DwHybridOpData*>(n->user_data);
  const TfLiteTensor* input = In(c, n, 0);
  const TfLiteTensor* filter = In(c, n, 1);
  const TfLiteTensor* bias = In(c, n, 2);
  TfLiteTensor* output = Out(c, n, 0);

  // EvalHybridPerChannel
  float output_activation_min, output_activation_max;
  switch (params->activation) {  // CalculateActivationRange<float>
    case kTfLiteActRelu:
      output_activation_min = 0;
      output_activation_max = std::numeric_limits<float>::max();
      break;
    case kTfLiteActRelu6:
      output_activation_min = 0;
      output_activation_max = 6;
      break;
    case kTfLiteActReluN1To1:
      output_activation_min = -1;
      output_activation_max = 1;
      break;
    default:
      output_activation_min = std::numeric_limits<float>::lowest();
      output_activation_max = std::numeric_limits<float>::max();
  }
  const int batch_size = SizeOfDimension(input, 0);
  XNNRT_ENSURE(c, batch_size != 0);
  const int input_size = static_cast<int>(NumElements(input) / batch_size);
  int8_t* quantized_input_ptr_batch = data->input_quantized.data();
  float* scaling_factors_ptr = data->scaling_factors.data();
  int32_t* input_offset_ptr = data->input_offsets.data();
  for (int b = 0; b < batch_size; ++b) {
    const int offset = b * input_size;
    PortableAsymmetricQuantizeFloats(GetTensorData<float>(input) + offset, input_size,
                                     quantized_input_ptr_batch + offset, &scaling_factors_ptr[b], &input_offset_ptr[b]);
  }
  const float* per_channel_scales =
      static_cast<const TfLiteAffineQuantization*>(filter->quantization.params)->scale->data;

  // DoDepthwiseConvHybridGeneral(thread_start=0, thread_end=output_rows, thread_dim=1) with the
  // stack accumulator of DoDepthwiseConvHybridGeneralStatic (2048 int32) or a heap buffer of
  // output_depth values when output_depth > 2048 (DepthwiseConvHybridGeneral).
  const int stride_width = params->stride_width;
  const int stride_height = params->stride_height;
  const int pad_width = data->padding.width;
  const int pad_height = data->padding.height;
  const int depth_multiplier = params->depth_multiplier;
  const int dilation_width_factor = params->dilation_width_factor;
  const int dilation_height_factor = params->dilation_height_factor;
  const int batches = SizeOfDimension(input, 0);
  const int output_depth = SizeOfDimension(filter, 3);
  const int input_height = SizeOfDimension(input, 1);
  const int input_width = SizeOfDimension(input, 2);
  const int input_depth = SizeOfDimension(input, 3);
  const int filter_height = SizeOfDimension(filter, 1);
  const int filter_width = SizeOfDimension(filter, 2);
  const int output_rows = SizeOfDimension(output, 1);
  const int output_width = SizeOfDimension(output, 2);
  const int acc_buffer_size = kDwStaticAccBufferMaxSize < output_depth ? output_depth : kDwStaticAccBufferMaxSize;
  int32_t* acc_buffer = data->acc_buffer.data();  // allocated by Prepare
  const int kOutputPixelsInAccBuffer = acc_buffer_size / output_depth;
  const int8_t* input_data = quantized_input_ptr_batch;
  const int8_t* filter_data = GetTensorData<int8_t>(filter);
  const float* bias_data = GetTensorData<float>(bias);
  const int input_height_stride = input_depth * input_width;
  const int input_batch_stride = input_height_stride * input_height;
  const int filter_height_stride = output_depth * filter_width;
  const int row_start = 0, row_end = output_rows;
  float* output_ptr = GetTensorData<float>(output);
  const int batch_step = (output_rows + row_start - row_end) * output_width * output_depth;
  for (int b = 0; b < batches; ++b) {
    float input_scale = scaling_factors_ptr[b];
    int32_t input_offset = input_offset_ptr[b];
    for (int out_y = row_start; out_y < row_end; ++out_y) {
      const int in_y_origin = (out_y * stride_height) - pad_height;
      const int filter_y_start = std::max(0, (-in_y_origin + dilation_height_factor - 1) / dilation_height_factor);
      const int filter_y_end =
          std::min(filter_height, (input_height - in_y_origin + dilation_height_factor - 1) / dilation_height_factor);
      for (int out_x_buffer_start = 0; out_x_buffer_start < output_width;
           out_x_buffer_start += kOutputPixelsInAccBuffer) {
        const int out_x_buffer_end = std::min(output_width, out_x_buffer_start + kOutputPixelsInAccBuffer);
        const int num_output_pixels = out_x_buffer_end - out_x_buffer_start;
        std::memset(acc_buffer, 0, sizeof(acc_buffer[0]) * Ix(output_depth * num_output_pixels));
        for (int filter_y = filter_y_start; filter_y < filter_y_end; ++filter_y) {
          const int in_y = in_y_origin + dilation_height_factor * filter_y;
          const int8_t* row_input = input_data + in_y * input_height_stride + b * input_batch_stride;
          const int8_t* row_filter = filter_data + filter_y * filter_height_stride;
          if (depth_multiplier == 1) {
            QuantizedDepthwiseConvAccumRowDepthMultiplier1(stride_width, dilation_width_factor, input_depth,
                                                           input_width, row_input, static_cast<int16_t>(-input_offset),
                                                           pad_width, filter_width, row_filter, out_x_buffer_start,
                                                           out_x_buffer_end, acc_buffer);
          } else {
            QuantizedDepthwiseConvAccumRowGeneric(stride_width, dilation_width_factor, input_depth, input_width,
                                                  row_input, static_cast<int16_t>(-input_offset), pad_width,
                                                  depth_multiplier, filter_width, row_filter, out_x_buffer_start,
                                                  out_x_buffer_end, output_depth, acc_buffer);
          }
        }
        const int num_output_values = output_depth * num_output_pixels;
        // xnnrt: pixels outer, channels inner (TFLite: channels outer): every output value is
        // computed by the same expression, only the visiting order changes (contiguous writes).
        for (int px = 0; px < num_output_pixels; ++px) {
          for (int ch = 0; ch < output_depth; ch++) {
            const int loc = px * output_depth + ch;
            const int32_t acc = acc_buffer[loc];
            float float_acc = static_cast<float>(acc) * input_scale * per_channel_scales[ch];
            float_acc += bias_data[ch];
            float_acc = std::max(float_acc, output_activation_min);
            float_acc = std::min(float_acc, output_activation_max);
            output_ptr[loc] = float_acc;
          }
        }
        output_ptr += num_output_values;
      }
    }
    output_ptr += batch_step;
  }
  return kTfLiteOk;
}

// =================================================================================================
void* ReshapeInit() { return new ReshapeOpData; }
void ReshapeFree(void* p) { delete static_cast<ReshapeOpData*>(p); }
TfLiteStatus ShapeEval(TfLiteContext* c, TfLiteNode* n) { return ShapeFill(c, n); }

// Load-time type checks (Kernel::check): the op/type combinations of docs/DESIGN.md.
inline TfLiteType T(const TfLiteContext* c, const TfLiteNode* n, bool out, int i) {
  const TfLiteIntArray* a = out ? n->outputs : n->inputs;
  if (i >= a->size || a->data[i] < 0) return kTfLiteNoType;
  return c->tensors[a->data[i]].type;
}
#define IN_T(i) T(c, n, false, i)
#define OUT_T(i) T(c, n, true, i)
const char* CheckDequantize(const TfLiteContext* c, const TfLiteNode* n) {
  return n->inputs->size == 1 && IN_T(0) == kTfLiteFloat16 && OUT_T(0) == kTfLiteFloat32
             ? nullptr
             : "DEQUANTIZE: only FLOAT16 -> FLOAT32";
}
const char* CheckGather(const TfLiteContext* c, const TfLiteNode* n) {
  return n->inputs->size == 2 && (IN_T(0) == kTfLiteFloat32 || IN_T(0) == kTfLiteInt32) && IN_T(1) == kTfLiteInt32 &&
                 OUT_T(0) == IN_T(0)
             ? nullptr
             : "GATHER: only FLOAT32/INT32 params with INT32 indices";
}
const char* CheckPack(const TfLiteContext* c, const TfLiteNode* n) {
  for (int i = 0; i < n->inputs->size; ++i)
    if (IN_T(i) != IN_T(0)) return "PACK: mixed input types";
  return (IN_T(0) == kTfLiteFloat32 || IN_T(0) == kTfLiteInt32) && OUT_T(0) == IN_T(0) ? nullptr
                                                                                       : "PACK: only FLOAT32/INT32";
}
const char* CheckTile(const TfLiteContext* c, const TfLiteNode* n) {
  return n->inputs->size == 2 && IN_T(0) == kTfLiteFloat32 && IN_T(1) == kTfLiteInt32 && OUT_T(0) == kTfLiteFloat32
             ? nullptr
             : "TILE: only FLOAT32 with INT32 multiples";
}
const char* CheckStridedSlice(const TfLiteContext* c, const TfLiteNode* n) {
  return n->inputs->size == 4 && (IN_T(0) == kTfLiteFloat32 || IN_T(0) == kTfLiteInt32 || IN_T(0) == kTfLiteInt64) &&
                 IN_T(1) == kTfLiteInt32 && IN_T(2) == kTfLiteInt32 && IN_T(3) == kTfLiteInt32 && OUT_T(0) == IN_T(0)
             ? nullptr
             : "STRIDED_SLICE: only FLOAT32/INT32/INT64 with INT32 begin/end/strides";
}
const char* CheckShape(const TfLiteContext* /*c*/, const TfLiteNode* n) {
  const auto* p = static_cast<const TfLiteShapeParams*>(n->builtin_data);
  return n->inputs->size == 1 && (p->out_type == kTfLiteInt32 || p->out_type == kTfLiteInt64)
             ? nullptr
             : "SHAPE: only INT32/INT64 output";
}
const char* CheckCast(const TfLiteContext* c, const TfLiteNode* n) {
  return n->inputs->size == 1 && IN_T(0) == kTfLiteInt64 && OUT_T(0) == kTfLiteInt32 ? nullptr
                                                                                     : "CAST: only INT64 -> INT32";
}
const char* CheckReshape(const TfLiteContext* c, const TfLiteNode* n) {
  return (IN_T(0) == kTfLiteFloat32 || IN_T(0) == kTfLiteInt8) && OUT_T(0) == IN_T(0) &&
                 (n->inputs->size == 1 || IN_T(1) == kTfLiteInt32)
             ? nullptr
             : "RESHAPE: only FLOAT32/INT8 with an INT32 shape";
}
const char* CheckConcatenation(const TfLiteContext* c, const TfLiteNode* n) {
  for (int i = 0; i < n->inputs->size; ++i)
    if (IN_T(i) != IN_T(0)) return "CONCATENATION: mixed input types";
  return (IN_T(0) == kTfLiteFloat32 || IN_T(0) == kTfLiteInt32 || IN_T(0) == kTfLiteInt64 || IN_T(0) == kTfLiteInt8) &&
                 OUT_T(0) == IN_T(0)
             ? nullptr
             : "CONCATENATION: only FLOAT32/INT32/INT64/INT8 (same quantization)";
}
const char* CheckExpandDims(const TfLiteContext* c, const TfLiteNode* n) {
  return n->inputs->size == 2 && IN_T(0) == kTfLiteFloat32 && IN_T(1) == kTfLiteInt32
             ? nullptr
             : "EXPAND_DIMS: only FLOAT32 with an INT32 axis";
}
const char* CheckReduceProd(const TfLiteContext* c, const TfLiteNode* n) {
  return n->inputs->size == 2 && IN_T(0) == kTfLiteInt32 && IN_T(1) == kTfLiteInt32 && OUT_T(0) == kTfLiteInt32
             ? nullptr
             : "REDUCE_PROD: only INT32";
}
const char* CheckDepthwiseConv(const TfLiteContext* c, const TfLiteNode* n) {
  if (n->inputs->size != 3 || IN_T(0) != kTfLiteFloat32 || IN_T(1) != kTfLiteInt8 || IN_T(2) != kTfLiteFloat32 ||
      OUT_T(0) != kTfLiteFloat32)
    return "DEPTHWISE_CONV_2D: only the hybrid form (FLOAT32 input/bias, INT8 filter) runs on "
           "xnnrt kernels; other forms must be taken by XNNPACK";
  const TfLiteTensor& f = c->tensors[n->inputs->data[1]];
  if (f.quantization.type != kTfLiteAffineQuantization)
    return "DEPTHWISE_CONV_2D hybrid: filter must be affine-quantized";
  return nullptr;
}
#undef IN_T
#undef OUT_T

const Kernel kDequantize = {CheckDequantize, nullptr, nullptr, DequantizePrepare, DequantizeEval};
const Kernel kGather = {CheckGather, nullptr, nullptr, GatherPrepare, GatherEval};
const Kernel kPack = {CheckPack, nullptr, nullptr, PackPrepare, PackEval};
const Kernel kTile = {CheckTile, nullptr, nullptr, TilePrepare, TileEval};
const Kernel kStridedSlice = {CheckStridedSlice, nullptr, nullptr, StridedSlicePrepare, StridedSliceEval};
const Kernel kShape = {CheckShape, nullptr, nullptr, ShapePrepare, ShapeEval};
const Kernel kCast = {CheckCast, nullptr, nullptr, CastPrepare, CastEval};
const Kernel kReshape = {CheckReshape, ReshapeInit, ReshapeFree, ReshapePrepare, ReshapeEval};
const Kernel kConcatenation = {CheckConcatenation, nullptr, nullptr, ConcatenationPrepare, ConcatenationEval};
const Kernel kExpandDims = {CheckExpandDims, nullptr, nullptr, ExpandDimsPrepare, ExpandDimsEval};
const Kernel kReduceProd = {CheckReduceProd, nullptr, nullptr, ReduceProdPrepare, ReduceProdEval};
const Kernel kDepthwiseConv = {CheckDepthwiseConv, DwInit, DwFree, DepthwiseConvPrepare, DepthwiseConvEval};

}  // namespace

const Kernel* FindKernel(int builtin_code) {
  switch (builtin_code) {
    case kTfLiteBuiltinDequantize:
      return &kDequantize;
    case kTfLiteBuiltinGather:
      return &kGather;
    case kTfLiteBuiltinPack:
      return &kPack;
    case kTfLiteBuiltinTile:
      return &kTile;
    case kTfLiteBuiltinStridedSlice:
      return &kStridedSlice;
    case kTfLiteBuiltinShape:
      return &kShape;
    case kTfLiteBuiltinCast:
      return &kCast;
    case kTfLiteBuiltinReshape:
      return &kReshape;
    case kTfLiteBuiltinConcatenation:
      return &kConcatenation;
    case kTfLiteBuiltinExpandDims:
      return &kExpandDims;
    case kTfLiteBuiltinReduceProd:
      return &kReduceProd;
    case kTfLiteBuiltinDepthwiseConv2d:
      return &kDepthwiseConv;
    default:
      return nullptr;
  }
}

}  // namespace kernels
}  // namespace xnnrt
