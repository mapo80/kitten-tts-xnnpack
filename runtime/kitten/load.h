// Turns the constants of the model file into working memory, over the file.
//
// The graphs first register what they need and where to store the pointer.
// Then the constants are written from the end of the region down, last one in
// the file first, so that each lands on bytes that were already read. The gap
// this needs is computed from the real offsets and closed afterwards. The peak
// is the size of the unpacked weights, not that plus the file.
#pragma once
#include <algorithm>
#include <map>
#include <tuple>
#include <vector>

#include "memory.h"
#include "unpack.h"

namespace kitten {
class Loader {
  struct Job {
    const uint8_t* from;
    size_t read, write;
    int rows, width, item, panel;  // item: 0 for packed integers, else bytes per value
    size_t to;
  };
  std::vector<Job> jobs;
  std::vector<std::pair<const void**, int>> links;
  std::map<std::tuple<const uint8_t*, int, int>, int> known;

  void add(const void** target, Job j) {
    auto [at, created] = known.try_emplace({j.from, j.item, j.panel}, int(jobs.size()));
    if (created) {
      j.write = size_t((j.rows + j.panel - 1) / j.panel * j.panel) * j.width * std::max(j.item, 1);
      jobs.push_back(j);
    }
    links.emplace_back(target, at->second);
  }

  // Row k of a matrix whose rows are interleaved in panels.
  template <class T>
  static void place(const Job& j, char* to, int k, const void* row) {
    T* o = reinterpret_cast<T*>(to) + size_t(k / j.panel) * j.panel * j.width + k % j.panel;
    auto from = static_cast<const T*>(row);
    for (int i = 0; i < j.width; i++) o[size_t(i) * j.panel] = from[i];
  }
  bool write(const Job& j, char* to) const {
    memset(to, 0, aligned(j.write));  // unused rows of the last panel
    if (j.item) {
      for (int k = 0; k < j.rows; k++) place<float>(j, to, k, j.from + size_t(k) * j.width * 4);
      return true;
    }
    std::vector<int8_t> line(j.width);
    return tables.decode(
        j.from, j.read, j.rows, j.width, [&](int) { return line.data(); },
        [&](int k) { place<int8_t>(j, to, k, line.data()); });
  }

 public:
  Unpacker tables;

  void floats(const float** target, const uint8_t* from, size_t rows, size_t width = 1, int panel = 1) {
    add(reinterpret_cast<const void**>(target),
        {from, rows * width * 4, 0, int(rows), int(width), 4, panel, 0});
  }
  void codes(const int8_t** target, const uint8_t* from, size_t size, int rows, int width, int panel) {
    add(reinterpret_cast<const void**>(target), {from, size, 0, rows, width, 0, panel, 0});
  }

  // The file may lie at the start of the arena or elsewhere.
  bool run(Region& region) {
    const uint8_t* file = reinterpret_cast<uint8_t*>(region.arena);
    std::vector<int> order(jobs.size());
    size_t total = 0, gap = 0, below = 0;
    ptrdiff_t end = 0;
    for (size_t i = 0; i < jobs.size(); i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return jobs[a].from < jobs[b].from; });
    for (int i : order) {
      Job& j = jobs[i];
      j.to = total;
      total += aligned(j.write);
      // Nothing written from here on may reach a byte still to be read.
      if (region.arena && j.from >= file && j.from < file + region.size())
        end = std::max(end, j.from + j.read - file);
      if (end > ptrdiff_t(below)) gap = std::max(gap, aligned(end - below));
      below = total;
    }
    char* before = region.arena;
    if (!region.reserve(total + gap) || (before && before != region.arena)) return false;
    char* base = region.arena;
    for (auto i = order.rbegin(); i != order.rend(); ++i)
      if (!write(jobs[*i], base + gap + jobs[*i].to)) return false;
    memmove(base, base + gap, total);
    region.take(total);
    for (auto [target, job] : links) *target = base + jobs[job].to;
    return true;
  }
};
}  // namespace kitten
