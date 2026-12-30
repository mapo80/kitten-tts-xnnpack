// Toom-Cook transforms for one-dimensional convolutions with four outputs.
//
// y[t] = sum w[u] x[t + u] for four t and R taps needs R + 3 multiplications
// instead of 4 R: evaluate both sides at 0, 1, -1, 2, -2, (1/2 when R = 4) and
// infinity, multiply, interpolate. The float error stays near 128 dB.
#pragma once
#include <utility>

#include "simd.h"

namespace kitten {
template <int R>
struct Toom {
  static constexpr int kPoints = R + 3;
  static constexpr float at[] = {0, 1, -1, 2, -2, 0.5f};  // then infinity

  // Rows: transposed inverse of the Vandermonde matrix at these points.
  static constexpr float input(int point, int row) {
    if constexpr (R == 3) {
      constexpr float m[6][6] = {{1, 0, -5 / 4.f, 0, 1 / 4.f, 0},
                                 {0, 2 / 3.f, 2 / 3.f, -1 / 6.f, -1 / 6.f, 0},
                                 {0, -2 / 3.f, 2 / 3.f, 1 / 6.f, -1 / 6.f, 0},
                                 {0, -1 / 12.f, -1 / 24.f, 1 / 12.f, 1 / 24.f, 0},
                                 {0, 1 / 12.f, -1 / 24.f, -1 / 12.f, 1 / 24.f, 0},
                                 {0, 4, 0, -5, 0, 1}};
      return m[point][row];
    } else {
      constexpr float m[7][7] = {{1, -2, -5 / 4.f, 5 / 2.f, 1 / 4.f, -1 / 2.f, 0},
                                 {0, -2 / 3.f, 2 / 3.f, 3 / 2.f, -1 / 6.f, -1 / 3.f, 0},
                                 {0, -2 / 9.f, 2 / 3.f, -7 / 18.f, -1 / 6.f, 1 / 9.f, 0},
                                 {0, 1 / 36.f, -1 / 24.f, -1 / 18.f, 1 / 24.f, 1 / 36.f, 0},
                                 {0, 1 / 60.f, -1 / 24.f, 0, 1 / 24.f, -1 / 60.f, 0},
                                 {0, 128 / 45.f, 0, -32 / 9.f, 0, 32 / 45.f, 0},
                                 {0, -2, 4, 5 / 2.f, -5, -1 / 2.f, 1}};
      return m[point][row];
    }
  }
  static constexpr float power(int point, int exponent, int highest) {
    if (point == kPoints - 1) return exponent == highest;
    float v = 1;
    while (exponent-- > 0) v *= at[point];
    return v;
  }
  static constexpr float weight(int point, int tap) { return power(point, tap, R - 1); }
  static constexpr float output(int row, int point) { return power(point, row, 3); }

  // sum of coefficient(k) * v[k], without the terms known to be zero.
  template <class C, int... K>
  static V combine(C coefficient, const V* v, std::integer_sequence<int, K...>) {
    V s{};
    ((coefficient(std::integral_constant<int, K>()) != 0
          ? void(s = madd(v[K], splat(coefficient(std::integral_constant<int, K>())), s))
          : void()),
     ...);
    return s;
  }
  template <int N, class F, int... I>
  static void each(F f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>()), ...);
  }
  // f(i) for constant i below N.
  template <int N, class F>
  static void each(F f) {
    each<N>(f, std::make_integer_sequence<int, N>());
  }

  static void weights(const V* taps, V* points) {
    each<kPoints>([&](auto p) {
      points[p] = combine([](auto k) { return weight(decltype(p)::value, decltype(k)::value); }, taps,
                          std::make_integer_sequence<int, R>());
    });
  }
  static void inputs(const V* rows, V* points) {
    each<kPoints>([&](auto p) {
      points[p] = combine([](auto k) { return input(decltype(p)::value, decltype(k)::value); }, rows,
                          std::make_integer_sequence<int, kPoints>());
    });
  }
  static void outputs(const V* points, V* rows) {
    each<4>([&](auto t) {
      rows[t] = combine([](auto k) { return output(decltype(t)::value, decltype(k)::value); }, points,
                        std::make_integer_sequence<int, kPoints>());
    });
  }
};
}  // namespace kitten
