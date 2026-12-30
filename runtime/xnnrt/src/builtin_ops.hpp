// Subset of tensorflow/lite/builtin_ops.h (TfLiteBuiltinOperator), TFLite v2.20.0.
// Values are taken from the flatbuffer schema enum, so they are identical by construction.
#pragma once

#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"

namespace xnnrt {
namespace tfl {

enum TfLiteBuiltinOperator {
  kTfLiteBuiltinAdd = ::tflite::BuiltinOperator_ADD,
  kTfLiteBuiltinBatchMatmul = ::tflite::BuiltinOperator_BATCH_MATMUL,
  kTfLiteBuiltinCast = ::tflite::BuiltinOperator_CAST,
  kTfLiteBuiltinConcatenation = ::tflite::BuiltinOperator_CONCATENATION,
  kTfLiteBuiltinConv2d = ::tflite::BuiltinOperator_CONV_2D,
  kTfLiteBuiltinDelegate = ::tflite::BuiltinOperator_DELEGATE,
  kTfLiteBuiltinDensify = ::tflite::BuiltinOperator_DENSIFY,
  kTfLiteBuiltinDepthwiseConv2d = ::tflite::BuiltinOperator_DEPTHWISE_CONV_2D,
  kTfLiteBuiltinDequantize = ::tflite::BuiltinOperator_DEQUANTIZE,
  kTfLiteBuiltinExpandDims = ::tflite::BuiltinOperator_EXPAND_DIMS,
  kTfLiteBuiltinFullyConnected = ::tflite::BuiltinOperator_FULLY_CONNECTED,
  kTfLiteBuiltinGather = ::tflite::BuiltinOperator_GATHER,
  kTfLiteBuiltinHardSwish = ::tflite::BuiltinOperator_HARD_SWISH,
  kTfLiteBuiltinLogistic = ::tflite::BuiltinOperator_LOGISTIC,
  kTfLiteBuiltinMaxPool2d = ::tflite::BuiltinOperator_MAX_POOL_2D,
  kTfLiteBuiltinMean = ::tflite::BuiltinOperator_MEAN,
  kTfLiteBuiltinMinimum = ::tflite::BuiltinOperator_MINIMUM,
  kTfLiteBuiltinMul = ::tflite::BuiltinOperator_MUL,
  kTfLiteBuiltinPack = ::tflite::BuiltinOperator_PACK,
  kTfLiteBuiltinPad = ::tflite::BuiltinOperator_PAD,
  kTfLiteBuiltinQuantize = ::tflite::BuiltinOperator_QUANTIZE,
  kTfLiteBuiltinReduceMax = ::tflite::BuiltinOperator_REDUCE_MAX,
  kTfLiteBuiltinReduceMin = ::tflite::BuiltinOperator_REDUCE_MIN,
  kTfLiteBuiltinReduceProd = ::tflite::BuiltinOperator_REDUCE_PROD,
  kTfLiteBuiltinRelu = ::tflite::BuiltinOperator_RELU,
  kTfLiteBuiltinRelu0To1 = ::tflite::BuiltinOperator_RELU_0_TO_1,
  kTfLiteBuiltinReshape = ::tflite::BuiltinOperator_RESHAPE,
  kTfLiteBuiltinResizeBilinear = ::tflite::BuiltinOperator_RESIZE_BILINEAR,
  kTfLiteBuiltinShape = ::tflite::BuiltinOperator_SHAPE,
  kTfLiteBuiltinSlice = ::tflite::BuiltinOperator_SLICE,
  kTfLiteBuiltinSoftmax = ::tflite::BuiltinOperator_SOFTMAX,
  kTfLiteBuiltinSplit = ::tflite::BuiltinOperator_SPLIT,
  kTfLiteBuiltinStridedSlice = ::tflite::BuiltinOperator_STRIDED_SLICE,
  kTfLiteBuiltinSum = ::tflite::BuiltinOperator_SUM,
  kTfLiteBuiltinTile = ::tflite::BuiltinOperator_TILE,
  kTfLiteBuiltinTranspose = ::tflite::BuiltinOperator_TRANSPOSE,
  kTfLiteBuiltinTransposeConv = ::tflite::BuiltinOperator_TRANSPOSE_CONV,
};

}  // namespace tfl
}  // namespace xnnrt
