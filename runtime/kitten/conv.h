// One-dimensional convolutions on XNNPACK's float GEMM microkernel.
//
// Weights stay in memory as signed bytes, in panels of eight output channels.
// Only the panel in use is expanded to float, so a layer costs a quarter of a
// float layer. Kernels wider than one read their
// input through a sliding window. The window holds the padding and the rows
// that an in-place convolution is about to overwrite. Most of them also trade
// multiplications for additions, see toom.h.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>

#include "simd.h"
#include "toom.h"

// Conv::kRows and Conv::kPanel are the rows and columns of this microkernel.
#ifdef __wasm_relaxed_simd__
#define KITTEN_GEMM xnn_f32_gemm_ukernel_4x16__wasmrelaxedsimd_fma_loadsplat
#define KITTEN_ROWS 4
#else
#define KITTEN_GEMM xnn_f32_gemm_ukernel_5x16__wasmsimd_splat
#define KITTEN_ROWS 5
#endif
extern "C" void KITTEN_GEMM(size_t mr, size_t nc, size_t kc, const float* a, size_t a_stride, const float* w,
                            float* c, size_t cm_stride, size_t cn_stride, const void* params);

namespace kitten {
struct Conv {
  static constexpr int kRows = KITTEN_ROWS, kPanel = 16;
  static constexpr int kWindow = 1 << 14;  // floats, about the L1 cache

  int in, out, kernel, stride, dilation, pad;
  const int8_t* codes;   // [panels][kernel * in][kPanel], or null for float weights
  const float* weights;  // [panels][kernel * in][kPanel]
  const float* scale;    // code scale per output channel, repeated every scales
  int scales;
  const float* bias;

  int width() const { return kernel * in; }
  int panels() const { return (out + kPanel - 1) / kPanel; }
  int rows(int n) const { return (n + 2 * pad - (kernel - 1) * dilation + stride - 1) / stride; }
  bool inplace() const { return kernel > 1 && in == out && stride == 1 && rows(1) == 1; }
  // Output rows per window.
  int block() const { return std::max(kRows * 4, kWindow / (in * stride) / kRows * kRows); }

  // Toom-Cook takes three taps, or segments of four: as long as a tile, so that
  // all segments share the points of the input.
  static constexpr int kTiles = 40;  // of four output rows at a time
  bool splits() const { return kernel > 1 && stride == 1 && codes; }
  int taps() const { return kernel == 3 ? 3 : 4; }
  int segments() const { return (kernel + taps() - 1) / taps(); }

  size_t scratch() const {
    if (splits()) {
      const size_t points = taps() + 3, panel = (size_t(segments()) * in + 1) * kPanel;
      return points * (panels() * panel + (kTiles + segments() - 1) * in + kTiles * aligned(out)) +
             (4 * kTiles + taps() - 1) * in;
    }
    return (width() + 1) * kPanel + (kernel > 1 ? size_t(block() * stride + kernel) * in : 0);
  }
  static int aligned(int n) { return (n + 3) & ~3; }

  // Eight codes as floats, by way of 16 and 32 bits.
  static void widen(const int8_t* q, V& low, V& high) {
    using B = int8_t __attribute__((vector_size(8)));
    using H = int16_t __attribute__((vector_size(16)));
    B b;
    memcpy(&b, q, 8);
    const H h = __builtin_convertvector(b, H);
    low = __builtin_convertvector(__builtin_convertvector(__builtin_shufflevector(h, h, 0, 1, 2, 3), VI), V);
    high = __builtin_convertvector(__builtin_convertvector(__builtin_shufflevector(h, h, 4, 5, 6, 7), VI), V);
  }

  // Bias, then the weights of eight channels, as the microkernel wants them.
  void expand(int panel, float* w) const {
    const int first = panel * kPanel, count = std::min(kPanel, out - first), n = width();
    for (int j = 0; j < kPanel; j++) w[j] = j < count ? bias[first + j] : 0;
    w += kPanel;
    if (!codes) {
      memcpy(w, weights + size_t(panel) * n * kPanel, size_t(n) * kPanel * 4);
      return;
    }
    float s[kPanel];
    scales_of(panel, s);
    const int8_t* q = codes + size_t(panel) * n * kPanel;
    for (int j = 0; j < kPanel; j += 8) {
      const V low = load(s + j), high = load(s + j + 4);
      for (int i = j; i < n * kPanel; i += kPanel) {
        V a, b;
        widen(q + i, a, b);
        store(w + i, a * low);
        store(w + i + 4, b * high);
      }
    }
  }
  void scales_of(int panel, float* s) const {
    for (int j = 0; j < kPanel; j++) {
      const int k = panel * kPanel + j;
      s[j] = k < out ? scale[k % scales] : 0;
    }
  }

  // n input rows spaced a floats apart, output rows spaced c floats apart.
  void multiply(const float* x, int n, int a, float* y, int c, float* w) const {
    for (int p = 0; p < panels(); p++) {
      expand(p, w);
      gemm(n, std::min(kPanel, out - p * kPanel), width(), x, a, w, y + p * kPanel, c);
    }
  }

  static void gemm(int rows, int cols, int width, const float* x, int a, const float* w, float* y, int c) {
    for (int t = 0; t < rows; t += kRows)
      KITTEN_GEMM(std::min(kRows, rows - t), cols, width * 4, x + size_t(t) * a, a * 4, w, y + size_t(t) * c,
                  c * 4, kPanel * 4, nullptr);
  }

  // Copy rows [from, from + number) of a phase. Rows outside the input are zero.
  void fill(const float* x, int n, int phase, int from, int number, float* o) const {
    for (int i = from; i < from + number; i++, o += in) {
      const int row = phase + i * dilation;
      if (i < 0 || row >= n)
        memset(o, 0, in * 4);
      else
        memcpy(o, x + size_t(row) * in, in * 4);
    }
  }

  [[gnu::noinline]] void run(const float* x, int n, float* y, float* temp) const {
    if (kernel == 1) return multiply(x, n, in, y, out, temp);
    if (splits()) return taps() == 3 ? split<3>(x, n, y, temp) : split<4>(x, n, y, temp);
    float* window = temp + (width() + 1) * kPanel;
    const int total = rows(n), keep = std::max(kernel - stride, 0);
    fill(x, n, 0, -pad, keep, window);
    for (int t = 0; t < total; t += block()) {
      const int now = std::min(block(), total - t);
      fill(x, n, 0, t * stride - pad + keep, (now - 1) * stride + kernel - keep, window + size_t(keep) * in);
      multiply(window, now, stride * in, y + size_t(t) * out, out, temp);
      memmove(window, window + size_t(now) * stride * in, size_t(keep) * in * 4);
    }
  }

  template <int R>
  void split(const float* x, int n, float* y, float* temp) const {
    using T = Toom<R>;
    constexpr int P = T::kPoints;
    const int parts = segments(), wide = parts * in, c = aligned(out);
    const size_t panel = size_t(wide + 1) * kPanel, layer = panels() * panel, ahead = kTiles + parts - 1;
    float *w = temp, *points = w + P * layer, *products = points + P * ahead * in,
          *window = products + P * kTiles * c;
    // Weights at every point. The kernel is padded with zero taps at its end.
    for (int p = 0; p < panels(); p++) {
      float s[kPanel];
      scales_of(p, s);
      const int8_t* q = codes + size_t(p) * width() * kPanel;
      for (int k = 0; k < P; k++) memset(w + k * layer + p * panel, 0, kPanel * 4);  // no bias here
      for (int part = 0; part < parts; part++)
        for (int i = 0; i < in * kPanel; i += 8) {
          V low[R], high[R], a[P], b[P];
          for (int k = 0; k < R; k++) {
            const int tap = part * R + k;
            if (tap < kernel)
              widen(q + size_t(tap) * in * kPanel + i, low[k], high[k]);
            else
              low[k] = high[k] = V{};
          }
          T::weights(low, a);
          T::weights(high, b);
          for (int k = 0; k < P; k++) {
            float* o = w + k * layer + p * panel + size_t(part * in + 1) * kPanel + i;
            store(o, a[k] * load(s + i % kPanel));
            store(o + 4, b[k] * load(s + i % kPanel + 4));
          }
        }
    }
    // Rows of equal index modulo the dilation form independent sequences.
    for (int phase = 0; phase < std::min(dilation, n); phase++) {
      const int total = (n - phase + dilation - 1) / dilation, side = (kernel - 1) / 2;
      // Points of tile i come from rows [4 i - side, 4 i - side + P).
      int ready = 0;  // tiles whose points are known, relative to the block
      fill(x, n, phase, -side, R - 1, window);
      for (int t = 0, next = R - 1 - side; t < total; t += 4 * kTiles) {
        const int now = std::min(kTiles, (total - t + 3) / 4), add = now + parts - 1 - ready;
        // At most kTiles at a time go through the window.
        for (int done = 0; done < add;) {
          const int some = std::min(kTiles, add - done);
          fill(x, n, phase, next, 4 * some, window + size_t(R - 1) * in);
          next += 4 * some;
          for (int i = 0; i < some; i++)
            lanes(in, [&](int j, auto l) {
              V r[P], v[P];
              for (int k = 0; k < P; k++) r[k] = l.get(window + size_t(4 * i + k) * in + j);
              T::inputs(r, v);
              for (int k = 0; k < P; k++) l.put(points + (k * ahead + ready + done + i) * in + j, v[k]);
            });
          memmove(window, window + size_t(4 * some) * in, size_t(R - 1) * in * 4);
          done += some;
        }
        for (int k = 0; k < P; k++)
          for (int p = 0; p < panels(); p++)
            gemm(now, std::min(kPanel, out - p * kPanel), wide, points + k * ahead * in, in,
                 w + k * layer + p * panel, products + size_t(k) * kTiles * c + p * kPanel, c);
        for (int i = 0; i < now; i++) {
          float* o[4];
          const int count = std::min(4, total - t - 4 * i);
          for (int k = 0; k < count; k++) o[k] = y + size_t(phase + (t + 4 * i + k) * dilation) * out;
          lanes(out, [&](int j, auto l) {
            V v[P], r[4];
            for (int k = 0; k < P; k++) v[k] = l.get(products + (size_t(k) * kTiles + i) * c + j);
            T::outputs(v, r);
            for (int k = 0; k < count; k++) l.put(o[k] + j, r[k] + l.get(bias + j));
          });
        }
        ready = parts - 1;
        for (int k = 0; k < P; k++)
          memmove(points + k * ahead * in, points + (k * ahead + now) * in, size_t(ready) * in * 4);
      }
    }
  }
};
}  // namespace kitten
