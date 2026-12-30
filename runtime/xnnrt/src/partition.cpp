// Copyright 2018-2025 The TensorFlow Authors; modifications for xnnrt. Apache License 2.0.
//
// Port of tensorflow/lite/graph_info.cc (TFLite v2.20.0) PartitionGraphIntoIndependentNodeSubsets,
// without control edges (always empty here, see partition.hpp). Same algorithm, same order.
#include "partition.hpp"

#include <algorithm>

namespace xnnrt {

namespace {

template <class T>
void Uniquefy(std::vector<T>* items) {
  std::sort(items->begin(), items->end());
  items->erase(std::unique(items->begin(), items->end()), items->end());
}

class PartitionGraphIntoIndependentNodeSubsetsImpl {
 public:
  PartitionGraphIntoIndependentNodeSubsetsImpl(const PartitionGraphInfo& info,
                                               const std::vector<int>& nodes_to_partition, int num_total_nodes,
                                               std::vector<NodeSubset>* node_subsets)
      : info_(info), node_subsets_(node_subsets), node_type_(Ix(num_total_nodes), NodeSubset::kTfNonPartition) {
    for (int node_index : nodes_to_partition) {
      node_type_[Ix(node_index)] = NodeSubset::kTfPartition;
    }
  }

  void Partition() {
    node_subsets_->clear();
    tensor_epochs_.clear();
    tensor_epochs_.resize(Ix(info_.num_tensors), kEpochAlwaysReady);
    node_epochs_.clear();
    node_epochs_.resize(info_.execution_plan.size(), kEpochNotReady);
    // Set computed tensors to be kEpochNotReady (initializer set everything to
    // AlwaysReady).
    for (size_t node_index = 0; node_index < info_.execution_plan.size(); node_index++) {
      const tfl::TfLiteNode& node = *info_.nodes[node_index];
      for (int k = 0; k < node.outputs->size; ++k) {
        const int output_tensor_index = node.outputs->data[k];
        if (output_tensor_index == tfl::kTfLiteOptionalTensor) continue;
        tensor_epochs_[Ix(output_tensor_index)] = kEpochNotReady;
      }
    }

    // Do a graph traversal where each iteration in the loop is an epoch
    // that corresponds to a node sub set that only contains nodes that are of
    // the same node_type_.
    while (true) {
      BuildNodeSubset();
      if (node_subsets_->back().nodes.empty()) {
        node_subsets_->pop_back();
        break;
      }
    }

    // Mark model outputs as node sub set outputs. All the rest have already
    // been identified.
    for (int output_index : info_.outputs) {
      int output_epoch = tensor_epochs_[Ix(output_index)];
      if (output_epoch == kEpochAlwaysReady) {
        // This happens when an input of subgraph is also an output of subgraph.
        continue;
      }
      NodeSubset& output_subset = (*node_subsets_)[Ix(output_epoch)];
      output_subset.output_tensors.push_back(output_index);
    }
    // Make sure every node sub set's inputs and outputs are unique, since the
    // list of inputs and outputs is generated in a way that produces
    // duplicates.
    for (NodeSubset& node_subset : *node_subsets_) {
      // Sort and uniquefy using standard library algorithms.
      Uniquefy(&node_subset.input_tensors);
      Uniquefy(&node_subset.output_tensors);
    }
  }

 private:
  enum { kEpochNotReady = -1, kEpochAlwaysReady = -2 };

  bool UpdateNode(int node_index) {
    const tfl::TfLiteNode& node = *info_.nodes[Ix(node_index)];
    NodeSubset& current_subset = node_subsets_->back();
    int current_epoch = static_cast<int>(node_subsets_->size()) - 1;
    // Check if node is already done.
    if (node_epochs_[Ix(node_index)] != kEpochNotReady) {
      return false;
    }
    // See if all dependencies of this node are already assigned to a
    // node sub set.
    for (int k = 0; k < node.inputs->size; ++k) {
      const int input_tensor_index = node.inputs->data[k];
      if (input_tensor_index != tfl::kTfLiteOptionalTensor &&
          tensor_epochs_[Ix(input_tensor_index)] == kEpochNotReady) {
        return false;
      }
    }
    // (no control edges)

    int original_node_idx = info_.execution_plan[Ix(node_index)];
    // When we are starting a new epoch, the first ready node defines
    // the type of that epoch.
    if (current_subset.type == NodeSubset::kTfUnexplored) {
      current_subset.type = node_type_[Ix(original_node_idx)];
    }
    // The node gets assigned to this epoch if it is the same type as
    // the epoch's assigned type. Note, if this is the current ready
    // node encountered during this epoch, this condition will be
    // automatically true.
    if (current_subset.type == node_type_[Ix(original_node_idx)]) {
      node_epochs_[Ix(node_index)] = current_epoch;
      current_subset.nodes.push_back(original_node_idx);
      // All outputs of this node now are assigned to this epoch as
      // well.
      for (int k = 0; k < node.outputs->size; ++k) {
        const int output_tensor_index = node.outputs->data[k];
        if (output_tensor_index == tfl::kTfLiteOptionalTensor) continue;
        tensor_epochs_[Ix(output_tensor_index)] = current_epoch;
      }
      // Look at our inputs one more time to update that tensor's
      // epochs' outputs
      for (int k = 0; k < node.inputs->size; ++k) {
        const int input_tensor_index = node.inputs->data[k];
        if (input_tensor_index == tfl::kTfLiteOptionalTensor) {
          continue;
        }
        int input_epoch = tensor_epochs_[Ix(input_tensor_index)];
        int node_epoch = current_epoch;
        if (input_epoch != node_epoch) {
          current_subset.input_tensors.push_back(input_tensor_index);
          // Set inputs to be outputs of the node sub set where they reside.
          // the if condition makes sure inputs to the whole computation
          // are not included (i.e. those initialized to -2 above).
          if (input_epoch >= 0) {
            NodeSubset& input_subset = (*node_subsets_)[Ix(input_epoch)];
            input_subset.output_tensors.push_back(input_tensor_index);
          }
        }
      }
      return true;
    } else {
      return false;
    }
  }

  // Completely populates the current node_subset by doing graph traversal
  void BuildNodeSubset() {
    node_subsets_->emplace_back(NodeSubset());
    // loop until no more nodes can be updated.
    while (true) {
      bool did_something = false;
      for (int node_index = 0; node_index < static_cast<int>(info_.execution_plan.size()); node_index++) {
        if (UpdateNode(node_index)) {
          did_something = true;
        }
        // greedily == true: never return early.
      }
      if (!did_something) return;
    }
  }

  const PartitionGraphInfo& info_;
  std::vector<NodeSubset>* node_subsets_;
  std::vector<NodeSubset::Type> node_type_;
  std::vector<int> tensor_epochs_;
  std::vector<int> node_epochs_;
};

}  // namespace

void PartitionGraphIntoIndependentNodeSubsets(const PartitionGraphInfo& info,
                                              const std::vector<int>& nodes_to_partition, int num_total_nodes,
                                              std::vector<NodeSubset>* node_subsets) {
  PartitionGraphIntoIndependentNodeSubsetsImpl(info, nodes_to_partition, num_total_nodes, node_subsets).Partition();
}

}  // namespace xnnrt
