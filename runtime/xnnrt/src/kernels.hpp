// Copyright 2017-2025 The TensorFlow Authors; modifications for xnnrt. Apache License 2.0.
//
// xnnrt kernels for the nodes the XNNPACK delegate does not take. Each is a port of the
// TensorFlow Lite 2.20.0 kernel the WASM build runs for that node (portable code paths: the WASM
// build has neither NEON nor __aarch64__ nor SSE), restricted to the type/parameter combinations
// listed in docs/DESIGN.md. Prepare() mirrors the TFLite kernel's Prepare (validation, output
// shape, constant/dynamic output marking); Eval() computes the output.
#pragma once

#include "compat.hpp"

namespace xnnrt {
namespace kernels {

struct Kernel {
  // Load-time check of the node's types/arity against what xnnrt implements: nullptr if
  // supported, otherwise a message. Shapes are not checked here (they may be data-dependent).
  const char* (*check)(const tfl::TfLiteContext* context, const tfl::TfLiteNode* node);
  void* (*init)();                // per-node state (may be null)
  void (*free)(void* user_data);  // (may be null)
  tfl::TfLiteStatus (*prepare)(tfl::TfLiteContext* context, tfl::TfLiteNode* node);
  tfl::TfLiteStatus (*eval)(tfl::TfLiteContext* context, tfl::TfLiteNode* node);
};

// Kernel for a builtin operator, or nullptr if xnnrt has none.
const Kernel* FindKernel(int builtin_code);

// Marks/allocation hooks provided by the interpreter (tensor memory lives there).
void SetTensorToDynamic(tfl::TfLiteTensor* tensor);
void SetTensorToPersistentRo(tfl::TfLiteTensor* tensor);

}  // namespace kernels
}  // namespace xnnrt
