// Lossless expansion of the integer weights. conversion/entropy.py documents
// the format and holds the encoder. Safe on malformed data: false, never a
// read or write outside the given ranges.
#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "simd.h"
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace kitten {
class Unpacker {
  static constexpr int kBits = 12, kSlots = 1 << kBits, kLanes = 16;
  static constexpr uint32_t kLow = 1 << 16;
  int count = 0;
  // Per table and slot: symbol + 128, frequency - 1, slot - first slot.
  std::vector<uint32_t> slots;
  const uint8_t* source = nullptr;

  // One row. Lane is the state of its first symbol and moves on with it.
  static bool row(const uint32_t* table, uint32_t* state, int& lane, const uint8_t*& p, const uint8_t* end,
                  int8_t* out, int n) {
    for (int i = 0; i < n;) {
#ifdef __wasm_simd128__
      // Sixteen symbols read 32 bytes at most.
      if (lane == 0 && n - i >= kLanes && end - p >= 32) {
        for (int g = 0; g < kLanes; g += 4) p += four(table, state + g, p, out + i + g);
        i += kLanes;
        continue;
      }
#endif
      uint32_t x = state[lane];
      const uint32_t e = table[x & (kSlots - 1)];
      out[i++] = int8_t((e >> 24) - 128);
      x = ((e >> 12 & (kSlots - 1)) + 1) * (x >> kBits) + (e & (kSlots - 1));
      if (x < kLow) {
        if (p == end) return false;
        x = x << 16 | p[0] | p[1] << 8;
        p += 2;
      }
      state[lane] = x;
      lane = (lane + 1) % kLanes;
    }
    return true;
  }

#ifdef __wasm_simd128__
  // The same step on four states. Returns the bytes read.
  static int four(const uint32_t* table, uint32_t* state, const uint8_t* p, int8_t* out) {
    using U = uint32_t __attribute__((vector_size(16)));
    // Send the next 16-bit words, in order, to the lanes that need one.
    static const auto route = [] {
      std::array<std::array<uint8_t, 16>, 16> r;
      for (int mask = 0; mask < 16; mask++)
        for (int j = 0, word = 0; j < 4; word += mask >> j++ & 1)
          for (int b = 0; b < 4; b++) r[mask][4 * j + b] = mask >> j & 1 && b < 2 ? 2 * word + b : 255;
      return r;
    }();
    U x;
    memcpy(&x, state, 16);
    const U slot = x & (kSlots - 1);
    const U e = {table[slot[0]], table[slot[1]], table[slot[2]], table[slot[3]]};
    const v128_t top =
        wasm_i8x16_shuffle(e ^ 0x80000000u, e, 3, 7, 11, 15, 3, 7, 11, 15, 3, 7, 11, 15, 3, 7, 11, 15);
    wasm_v128_store32_lane(out, top, 0);
    x = ((e >> 12 & (kSlots - 1)) + 1) * (x >> kBits) + (e & (kSlots - 1));
    const VI low = x < kLow;
    const int mask = wasm_i32x4_bitmask(low);
    const U words = (U)wasm_i8x16_swizzle(wasm_v128_load64_zero(p), wasm_v128_load(route[mask].data()));
    x = (U)pick(low, (V)(x << 16 | words), (V)x);
    memcpy(state, &x, 16);
    return 2 * __builtin_popcount(mask);
  }
#endif

 public:
  // Read the tables, unless they are the ones already open.
  bool open(const uint8_t* p, size_t size) {
    if (p == source && p) return true;
    source = nullptr;
    const uint8_t *begin = p, *end = p + size;
    if (!p || !size) return false;
    count = *p++;
    slots.assign(size_t(count) * kSlots, 0);
    for (int t = 0; t < count; t++) {
      if (end - p < 2) return false;
      int symbol = int8_t(p[0]) + 128;
      const int last = symbol + p[1];
      p += 2;
      if (last > 255) return false;
      uint32_t slot = 0;
      for (; symbol <= last; symbol++) {
        if (p == end) return false;
        uint32_t f = *p++;
        if (f == 255) {
          if (end - p < 2) return false;
          f = p[0] | p[1] << 8;
          p += 2;
        }
        if (f > kSlots - slot) return false;
        for (uint32_t i = 0; i < f; i++)
          slots[t * kSlots + slot++] = uint32_t(symbol) << 24 | (f - 1) << 12 | i;
      }
      if (slot != kSlots) return false;
    }
    source = p == end ? begin : nullptr;
    return source;
  }

  // Decode channels rows of width codes. row(k) gives the place for row k and
  // done(k) follows it, so that a caller can reorder or scale each row.
  template <class Row, class Done>
  bool decode(const uint8_t* p, size_t size, int channels, int width, Row row_at, Done done) const {
    const uint8_t* end = p + size;
    if (size < 2 || size % 2 || channels < 1 || width < 1) return false;
    const int first = p[0], bits = p[1];
    const size_t head = (2 + (size_t(channels) * bits + 7) / 8 + 1) & ~size_t(1);
    if (bits > 8 || size < head + kLanes * 4) return false;
    const uint8_t* index = p + 2;
    p += head;
    uint32_t state[kLanes];
    for (auto& x : state) {
      x = p[0] | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24;
      p += 4;
    }
    int lane = 0;
    for (int k = 0; k < channels; k++) {
      int t = first;
      for (int b = 0; b < bits; b++) {
        const size_t at = size_t(k) * bits + b;
        t += (index[at / 8] >> at % 8 & 1) << b;
      }
      if (t >= count) return false;
      const uint32_t* table = &slots[t * kSlots];
      if (!row(table, state, lane, p, end, row_at(k), width)) return false;
      done(k);
    }
    for (auto x : state)
      if (x != kLow) return false;
    return p == end;
  }
};
}  // namespace kitten
