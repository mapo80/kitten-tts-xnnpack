// Memory of the WebAssembly executor: one region at the end of the heap.
//
//   [weights, constants | arena]
//
// The model file is read into it and replaced by its unpacked weights. Every
// sentence then places its activations in the arena. The heap grows only by what
// the longest sentence so far needs.
#pragma once
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace kitten {
constexpr size_t kAlign = 16;
inline size_t aligned(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

class Region {
  static constexpr size_t kSlack = 1 << 20;
  char* end = nullptr;

  // Extend the region, or start it where the heap ends now.
  bool grow(size_t bytes) {
    auto more = static_cast<char*>(sbrk(bytes));
    if (more == reinterpret_cast<char*>(-1)) return false;
    if (more != end) arena = more + (aligned(uintptr_t(more)) - uintptr_t(more));
    end = more + bytes;
    return true;
  }

 public:
  char* arena = nullptr;

  // Make the arena at least this large. Its contents may be lost.
  bool reserve(size_t bytes) {
    if (!end) {
      // Leave the allocator some room of its own below the region.
      void* volatile slack = malloc(kSlack);
      free(slack);
    }
    // Twice when something else has grown the heap in between.
    while (size_t(end - arena) < bytes)
      if (!grow(aligned(bytes - (end - arena) + kAlign))) return false;
    return true;
  }
  size_t size() const { return end - arena; }
  // Set the first bytes of the arena aside for good.
  void take(size_t bytes) { arena += bytes; }
};

// Lifetimes in steps, both ends included. Offsets never overlap in time and space.
struct Block {
  size_t size;
  int first, last;
  size_t offset;
};
// Insertion sort: stable, a few hundred items at most, and tiny.
template <class F>
void sort(std::vector<Block*>& v, F before) {
  for (size_t i = 1; i < v.size(); i++) {
    Block* b = v[i];
    size_t j = i;
    for (; j && before(b, v[j - 1]); j--) v[j] = v[j - 1];
    v[j] = b;
  }
}
inline size_t place(std::vector<Block>& blocks) {
  std::vector<Block*> order, near;
  for (auto& b : blocks) order.push_back(&b);
  sort(order, [](auto a, auto b) { return a->size > b->size; });
  size_t total = 0;
  for (size_t i = 0; i < order.size(); i++) {
    Block& b = *order[i];
    near.clear();
    for (size_t j = 0; j < i; j++)
      if (order[j]->first <= b.last && b.first <= order[j]->last) near.push_back(order[j]);
    sort(near, [](auto a, auto b) { return a->offset < b->offset; });
    // The smallest gap that fits, or the end.
    size_t end = 0, best = SIZE_MAX, gap = SIZE_MAX;
    for (auto other : near) {
      if (other->offset >= end + b.size && other->offset - end < gap) {
        gap = other->offset - end;
        best = end;
      }
      end = std::max(end, other->offset + other->size);
    }
    b.offset = best == SIZE_MAX ? end : best;
    total = std::max(total, b.offset + b.size);
  }
  return total;
}
}  // namespace kitten
