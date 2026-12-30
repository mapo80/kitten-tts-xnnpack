// Raw tensor CLI. The interpreter checks operator support during creation.
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#include "xnnrt/interpreter.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr
        << "Usage: xnnrt-run model.tflite input0.bin ... output0.bin ...\n";
    return 2;
  }
  std::ifstream file(argv[1], std::ios::binary);
  if (!file) {
    std::cerr << "Cannot open model\n";
    return 1;
  }
  std::vector<char> bytes(std::istreambuf_iterator<char>{file}, {});
  std::string err;
  auto rt = xnnrt::Interpreter::create(bytes.data(), bytes.size(), {}, &err);
  if (!rt) {
    std::cerr << "Cannot load model. " << err << "\n";
    return 1;
  }
  int inputs = rt->inputCount(), outputs = rt->outputCount();
  if (argc != 2 + inputs + outputs) {
    std::cerr << "Expected " << inputs << " input and " << outputs
              << " output paths\n";
    return 2;
  }
  for (int i = 0; i < inputs; i++) {
    auto t = rt->input(i);
    std::ifstream src(argv[2 + i], std::ios::binary);
    if (!src.read(static_cast<char*>(t->data()), t->bytes()) ||
        src.peek() != EOF) {
      std::cerr << "Input " << i << " must have " << t->bytes() << " bytes\n";
      return 1;
    }
  }
  if (rt->invoke() != xnnrt::Status::Ok) {
    std::cerr << rt->lastError() << "\n";
    return 1;
  }
  for (int i = 0; i < outputs; i++) {
    auto t = rt->output(i);
    std::ofstream out(argv[2 + inputs + i], std::ios::binary);
    out.write(static_cast<const char*>(t->data()), t->bytes());
    out.close();
    if (!out) {
      std::cerr << "Output write failed\n";
      return 1;
    }
  }
  std::cout << "Nodes " << rt->nodeCount() << ", XNNPACK partitions "
            << rt->xnnpackPartitions() << "\n";
}
