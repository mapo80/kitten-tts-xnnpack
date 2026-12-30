// The speech executor with every intermediate tensor kept and readable.
#include "../runtime/kitten/web.cpp"
namespace {
struct Traced {
  std::string name;
  Graph* graph;
  size_t step;
};
vector<Traced> traced;
vector<std::string> names[2];
}  // namespace
extern "C" {
// Tensors carry the number of the ONNX node that computes the same values.
EMSCRIPTEN_KEEPALIVE int probe_open(const uint8_t* bytes, int size) {
  for (auto g : {&enc, &dec}) {
    auto subgraph = GetModel(bytes)->subgraphs()->Get(g == &dec);
    names[g == &dec].clear();
    for (auto t : *subgraph->tensors()) names[g == &dec].push_back(t->name() ? t->name()->str() : "");
    g->keep = true;
  }
  if (!init_model(bytes, size)) return 0;
  for (auto g : {&enc, &dec})
    for (size_t i = 0; i < g->steps.size(); i++)
      traced.push_back({names[g == &dec][g->steps[i].outputs[1]], g, i});
  return traced.size();
}
EMSCRIPTEN_KEEPALIVE const char* probe_name(int i) { return traced[i].name.c_str(); }
EMSCRIPTEN_KEEPALIVE const char* probe_kind(int i) {
  auto& s = traced[i].graph->steps[traced[i].step];
  return s.name.empty() ? "CONV_2D" : s.name.c_str();
}
EMSCRIPTEN_KEEPALIVE const float* probe_data(int i) {
  auto& t = traced[i];
  return t.graph->ts[t.graph->steps[t.step].outputs[1]].data.f;
}
EMSCRIPTEN_KEEPALIVE int probe_size(int i) {
  auto& t = traced[i];
  return t.graph->ts[t.graph->steps[t.step].outputs[1]].bytes / 4;
}
// Run one decoder step again and return its milliseconds.
EMSCRIPTEN_KEEPALIVE double probe_time(int i) {
  auto& t = traced[i];
  const double start = emscripten_get_now();
  return t.graph->run(t.step, t.step + 1) ? emscripten_get_now() - start : -1;
}
}
