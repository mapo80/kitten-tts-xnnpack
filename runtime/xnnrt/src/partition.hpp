// Copyright 2018-2025 The TensorFlow Authors; modifications for xnnrt. Apache License 2.0.
#pragma once

#include <vector>

#include "compat.hpp"

namespace xnnrt {

// tensorflow/lite/graph_info.h NodeSubset.
struct NodeSubset {
  enum Type { kTfUnexplored = 0, kTfPartition, kTfNonPartition };
  Type type = kTfUnexplored;
  std::vector<int> nodes;
  std::vector<int> input_tensors;
  std::vector<int> output_tensors;
};

// View of the graph as tflite::InterpreterInfo exposes it (execution plan order).
struct PartitionGraphInfo {
  int num_tensors;
  std::vector<int> execution_plan;            // node indices, in plan order
  std::vector<const tfl::TfLiteNode*> nodes;  // nodes[execution plan position]
  std::vector<int> outputs;                   // graph outputs
};

// tflite::PartitionGraphIntoIndependentNodeSubsets (graph_info.cc, TFLite 2.20.0) with the
// arguments tflite::Subgraph::PartitionGraph passes in our case: greedily = true (delegate
// clustering not disabled), no control edges (no op has side effects: no resource tensors, no
// control flow), node fusion enabled (tensor preservation off).
void PartitionGraphIntoIndependentNodeSubsets(const PartitionGraphInfo& info,
                                              const std::vector<int>& nodes_to_partition, int num_total_nodes,
                                              std::vector<NodeSubset>* node_subsets);

}  // namespace xnnrt
