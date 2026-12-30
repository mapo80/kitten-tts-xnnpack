// Internal model graph: tensors and nodes as TFLite's InterpreterBuilder creates them.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "compat.hpp"

namespace xnnrt {

struct NodeRec {
  tfl::TfLiteNode node;
  tfl::TfLiteRegistration reg;
};

struct Graph {
  Graph() = default;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph();

  // Never resized after reading: TfLiteTensor pointers are kept by the delegate port.
  std::vector<tfl::TfLiteTensor> tensors;
  std::vector<std::string> tensor_names;
  std::vector<NodeRec> nodes;
  std::vector<int> inputs;
  std::vector<int> outputs;
  std::map<std::string, std::string> metadata;  // Model.metadata name -> buffer bytes
};

// Reads a .tflite flatbuffer (already copied by the caller; must outlive the graph: read-only
// tensors point into it). Mirrors tflite::InterpreterBuilder (TFLite 2.20.0,
// tensorflow/lite/core/interpreter_builder.cc: ParseTensors, ParseQuantization, ParseNodes) and
// the option parsing of tensorflow/compiler/mlir/lite/core/api/flatbuffer_conversions.cc, for
// the 31 operators of document-scanner-wasm's op resolver (same version ranges). Returns false
// with a message for anything outside that subset.
// *invalid_buffer is set to true when the buffer itself is rejected (size, identifier,
// flatbuffers::Verifier), false for any other failure.
bool ReadModel(const uint8_t* data, size_t size, bool allow_missing_identifier, Graph* graph, std::string* error,
               bool* invalid_buffer);

}  // namespace xnnrt
