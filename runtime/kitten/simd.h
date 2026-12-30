// Four-lane float math shared by the native and WebAssembly builds.
#pragma once
#include <cstdint>
#include <cstring>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace kitten {
using V = float __attribute__((vector_size(16)));
using VI = int32_t __attribute__((vector_size(16)));

inline V splat(float x) { return V{x, x, x, x}; }
inline V load(const float* p) {
  V v;
  memcpy(&v, p, 16);
  return v;
}
inline void store(float* p, V v) { memcpy(p, &v, 16); }
inline float sum(V v) { return v[0] + v[1] + v[2] + v[3]; }
inline V pick(VI mask, V a, V b) { return (V)(((VI)a & mask) | ((VI)b & ~mask)); }
// a * b + c, fused when the target can.
inline V madd(V a, V b, V c) {
#ifdef __wasm_relaxed_simd__
  return (V)wasm_f32x4_relaxed_madd((v128_t)a, (v128_t)b, (v128_t)c);
#else
  return a * b + c;
#endif
}
inline V round(V x) { return __builtin_elementwise_roundeven(x); }

// Calls f(j, lanes) over a row. The last call may cover fewer than four lanes,
// so the tail never touches memory beyond the row.
struct Full {
  static V get(const float* p) { return load(p); }
  static void put(float* p, V v) { store(p, v); }
};
struct Tail {
  int n;
  V get(const float* p) const {
    V v{};
    memcpy(&v, p, n * 4);
    return v;
  }
  void put(float* p, V v) const { memcpy(p, &v, n * 4); }
};
template <class F>
inline void lanes(int n, F f) {
  int j = 0;
  for (; j + 4 <= n; j += 4) f(j, Full{});
  if (j < n) f(j, Tail{n - j});
}

inline V exp(V x) {
  x = pick(x < -87.0f, splat(-87), pick(x > 88.0f, splat(88), x));
  V k = round(x * 1.44269504088896341f);
  V r = madd(k, splat(2.12194440e-4f), x - k * 0.693359375f);
  V y = madd(r, splat(1.9875691500e-4f), splat(1.3981999507e-3f));
  y = madd(y, r, splat(8.3334519073e-3f));
  y = madd(y, r, splat(4.1665795894e-2f));
  y = madd(y, r, splat(1.6666665459e-1f));
  y = madd(y, r, splat(5.0000001201e-1f));
  y = y * r * r + r + 1.0f;
  return y * (V)((__builtin_convertvector(k, VI) + 127) << 23);
}
inline V sigmoid(V x) { return 1.0f / (1.0f + exp(-x)); }
inline V tanh(V x) { return 1.0f - 2.0f / (exp(2.0f * x) + 1.0f); }

// sin(r) on [-pi/2, pi/2].
inline V sine(V r) {
  V s = r * r;
  V y = madd(s, splat(2.6083159809786593541503e-06f), splat(-0.0001981069071916863322258f));
  y = madd(y, s, splat(0.00833307858556509017944336f));
  y = madd(y, s, splat(-0.166666597127914428710938f));
  return madd(y * s, r, r);
}
inline V reduce(V x, V& k) {
  k = round(x * 0.318309886183790671538f);
  return x - k * 3.140625f - k * 9.67502593994140625e-4f - k * 1.509957990978376432e-7f;
}
inline V sin(V x) {
  V k, r = reduce(x, k);
  return (V)((VI)sine(r) ^ (__builtin_convertvector(k, VI) << 31));
}
inline V sin2(V x) {  // sin(x)^2, no sign needed
  V k, y = sine(reduce(x, k));
  return y * y;
}
}  // namespace kitten
