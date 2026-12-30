// Fixed-point kernels for the pinned KittenTTS graph. The public tensor
// representation is signed int8. Keep reductions and state in wider accumulators.
#pragma once
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tensorflow/lite/core/c/common.h"

namespace kitten {
using I = int32_t;
using L = int64_t;
using Q = int8_t;
using std::vector;
inline I rnd(L v, int bits) { return (v + (L(1) << (bits - 1))) >> bits; }
inline Q sat(I v) { return std::clamp(v, -127, 127); }
inline I dot(const Q* a, const Q* b, int n) {
#ifdef __wasm_simd128__
  // Both projections are multiples of 16. Widen before accumulating.
  v128_t acc = wasm_i32x4_splat(0);
  for (int i = 0; i < n; i += 16) {
    auto x = wasm_v128_load(a + i), y = wasm_v128_load(b + i);
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(x), wasm_i16x8_extend_low_i8x16(y)));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(x), wasm_i16x8_extend_high_i8x16(y)));
  }
  return wasm_i32x4_extract_lane(acc, 0) + wasm_i32x4_extract_lane(acc, 1) + wasm_i32x4_extract_lane(acc, 2) +
         wasm_i32x4_extract_lane(acc, 3);
#else
  I v = 0;
  for (int i = 0; i < n; ++i) v += I(a[i]) * b[i];
  return v;
#endif
}
inline I root(L v) {
  if (!v) return 1;
  L r = L(1) << ((65 - __builtin_clzll(v)) / 2);
  for (;;) {
    L y = (r + v / r) / 2;
    if (y >= r) return r;
    r = y;
  }
}

struct Kernel {
  TfLiteContext* ctx;
  TfLiteNode* node;
  TfLiteTensor* y;
  const I* p;
  const char* name;
  int count, n, c, h, w;
  Q* out;
  Kernel(TfLiteContext* ctx, TfLiteNode* node, const char* name)
      : ctx(ctx),
        node(node),
        y(ctx->tensors + node->outputs->data[0]),
        p(static_cast<const I*>(node->custom_initial_data)),
        name(name),
        count(node->inputs->size),
        n(in(0)->dims->data[2]),
        c(in(0)->dims->data[3]),
        h(n * p[0] + p[1]),
        w(p[2]),
        out(y->data.int8) {}
  TfLiteTensor* in(int i) const { return ctx->tensors + node->inputs->data[i]; }
  const Q* q(int i) const { return in(i)->data.int8; }
  const I* k(int i) const { return in(i)->data.i32; }
  bool is(const char* s) const { return !strcmp(s, name); }
  TfLiteStatus prepare() {
    if (h <= 0 || w <= 0 || h > 5000000) return kTfLiteError;
    auto dims = TfLiteIntArrayCreate(4);
    dims->data[0] = dims->data[1] = 1;
    dims->data[2] = h;
    dims->data[3] = w;
    return ctx->ResizeTensor(ctx, y, dims);
  }

  void normalize(bool adaptive) {
    // Mean and standard deviation in Q8 codes. AdaIN reduces time;
    // LayerNorm reduces channels. Style modulation and affine in Q12.
    const bool time = adaptive && p[3] != 0;
    const int rows = time ? c : n, width = time ? n : c;
    const int first = adaptive ? 2 : 1;
    const bool affine = count > first;
    const int* s = p + 4;  // scale factors in Q20 followed by inverse output scale
    vector<I> gain(c), bias(c);
    for (int j = 0; j < c; j++) {
      I a = affine ? rnd(L(q(first)[j]) * s[first], 8) : 4096;
      I b = affine ? rnd(L(q(first + 1)[j]) * s[first + 1], 8) : 0;
      if (adaptive) {
        I g = 4096 + rnd(L(q(1)[j]) * s[1], 8);
        a = rnd(L(a) * g, 12);
        b = rnd(L(b) * g, 12) + rnd(L(q(1)[j + c]) * s[1], 8);
      }
      I scale = p[3] == 2 ? rnd(L(s[count]) * k(count - 2)[j], 12) : s[count];
      gain[j] = rnd(L(a) * scale, 12);
      bias[j] = rnd(L(b) * scale, 12);
    }
    vector<L> sum(rows), ss(rows);
    for (int t = 0; t < n; t++)
      for (int j = 0; j < c; j++) {
        I a = q(0)[t * c + j];
        int b = time ? j : t;
        sum[b] += a;
        ss[b] += a * a;
      }
    vector<I> m(rows), inv(rows);
    for (int i = 0; i < rows; i++) {
      m[i] = (sum[i] * 256 + width * 128) / width - 128;
      // Do the division in two steps to avoid overflow on long utterances.
      L v = ss[i] * width - sum[i] * sum[i], den = L(width) * width;
      L var = (v / den) * 65536 + ((v % den) * 65536) / den;
      I val = root(var + s[count + 1]);
      inv[i] = (1 << 22) / val;
    }
    // Expand ternary Snake deltas once per channel, outside the time loop.
    vector<Q> snake;
    if (p[3] == 2) {
      snake.resize(c * 256);
      for (int j = 0; j < c; ++j) {
        Q* row = snake.data() + j * 256 + 128;
        int code = 0, byte = 0;
        for (int r = 1; r <= 127; ++r) {
          if ((r - 1) % 5 == 0) byte = uint8_t(q(count - 1)[j * 26 + (r - 1) / 5]);
          code -= byte % 3;
          byte /= 3;
          row[-r] = code;
          row[r] = sat(code + 2 * r);
        }
      }
    }
    auto apply = [&](int v0, int b, int j) {
      I a = rnd(L(v0 * 256 - m[b]) * inv[b], 10);
      I v = rnd(L(a) * gain[j], 12) + bias[j];
      if (p[3] == 1 && v < 0) v /= 5;
      Q z = sat(rnd(v, 12));
      return p[3] == 2 ? snake[j * 256 + 128 + z] : z;
    };
    // Long time axes reuse the same channel transform many times.
    if (time && n >= 512) {
      vector<Q> table(256 * c);
      for (int j = 0; j < c; j++)
        for (int z = -128; z < 128; z++) table[j * 256 + 128 + z] = apply(z, j, j);
      for (int t = 0; t < n; t++)
        for (int j = 0; j < c; j++) out[t * c + j] = table[j * 256 + 128 + q(0)[t * c + j]];
    } else {
      for (int t = 0; t < n; t++)
        for (int j = 0; j < c; j++) out[t * c + j] = apply(q(0)[t * c + j], time ? j : t, j);
    }
  }

  void lstm() {
    // ONNX IOFC gate order. XNNPACK has projected all input frames.
    // Hidden outputs are QS8 and the cell is a Q15 accumulator.
    const I* lut = k(3);
    auto th = [&](I x) { return x < 0 ? -lut[std::min(-x, 2048)] : lut[std::min(x, 2048)]; };
    for (int d = 0; d < 2; d++) {
      Q prev[128] = {};
      I cell[128] = {}, gate[512];
      for (int step = 0; step < n; step++) {
        int t = d ? n - 1 - step : step;
        for (int j = 0; j < 512; j++) {
          int l = d * 512 + j;
          I v = dot(q(1) + l * 128, prev, 128);
          I a = rnd(L(v) * k(2)[l], 20) + rnd(L(q(0)[t * 1024 + l]) * p[3], 16);
          gate[j] = j < 384 ? (32768 + th(a / 2)) / 2 : th(a);
        }
        for (int j = 0; j < 128; j++) {
          cell[j] = rnd(L(cell[j]) * gate[j + 256] + L(gate[j]) * gate[j + 384], 15);
          prev[j] = sat(rnd(L(th(rnd(cell[j], 7))) * gate[j + 128] * 127, 30));
        }
        memcpy(out + t * 256 + d * 128, prev, 128);
      }
    }
  }

  void attention() {
    vector<I> score(n);
    for (int head = 0; head < 12; head++)
      for (int i = 0; i < n; i++) {
        I best = INT32_MIN;
        int base = 64 * head;
        for (int t = 0; t < n; t++) {
          score[t] = dot(q(0) + i * c + base, q(1) + t * c + base, 64);
          best = std::max(best, score[t]);
        }
        I denom = 0;
        I acc[64] = {};
        for (int t = 0; t < n; t++) {
          int diff = rnd(L(best - score[t]) * p[3], 20);
          I a = k(3)[std::min(diff, 1024)];
          denom += a;
          for (int j = 0; j < 64; j++) acc[j] += a * q(2)[t * c + base + j];
        }
        for (int j = 0; j < 64; j++) out[i * c + base + j] = sat(rnd((L(acc[j]) * p[4]) / denom, 16));
      }
  }

  void source() {
    // Integrate f0 in turns (Q30), interpolate at the half-sample centers.
    // Noise tables represent the projected Gaussian, with deterministic seed.
    uint32_t rng = 42;
    L phase = 0;
    vector<L> a(n);
    for (int t = 0; t < n; t++) {
      L delta = L(q(0)[t]) * p[3];
      if (delta < 0) delta += L(1) << 30;
      a[t] = phase += delta * 300;
    }
    for (int i = 0; i < n * 300; i++) {
      int u = std::max(i - 150, 0), t = u / 300;
      L pos = a[t] + (a[std::min(t + 1, n - 1)] - a[t]) * (2 * (u % 300) + 1) / 600;
      if (i < 150) pos = a[0];
      int idx = (pos >> 18) & 4095;
      rng = rng * 1664525u + 1013904223u;
      int z = rng >> 20;
      auto narrow = [&](int a, int b) { return uint8_t(q(a)[2 * b]) + 256 * I(q(a)[2 * b + 1]); };
      int v = q(0)[i / 300] > p[4] ? narrow(1, idx) + q(2)[z] : narrow(3, z);
      out[10 + i] = q(4)[4096 + std::clamp(v, -4096, 4096)];
    }
    for (int i = 0; i < 10; i++) {
      out[i] = out[20 - i];
      out[h - 1 - i] = out[h - 21 + i];
    }
  }

  void inverse() {
    // iSTFT: 20-sample window, hop 5, trim ten samples from each side.
    // round(sqrt(i/2)) transitions at 2*k*(k+1)+1. No ties for integer i.
    static const auto compand = [] {
      std::array<Q, 32769> table{};
      int k = 0;
      for (int i = 0; i <= 32768; i++) {
        if (i > 2 * k * (k + 1)) ++k;
        table[i] = sat(k);
      }
      return table;
    }();
    vector<L> acc(h + 20);
    for (int t = 0; t < n; t++)
      for (int j = 0; j < 22; j++) {
        I mag = k(1)[128 + q(0)[t * 22 + j % 11]];
        I phase = k(2)[(j / 11) * 256 + 128 + q(0)[t * 22 + 11 + j % 11]];
        I v = rnd(L(mag) * phase, 14);
        for (int m = 0; m < 20; m++) acc[t * 5 + m] += L(v) * q(3)[j * 20 + m];
      }
    for (int i = 0; i < h; i++) {
      int p0 = i + 10;
      I env = 0;
      for (int m = p0 % 5; m < 20; m += 5)
        if (p0 >= m && p0 - m < n * 5) env += k(4)[m];
      I amplitude = rnd(acc[p0] * p[3] / std::max(env, 1), 10);
      I code = compand[std::min(std::abs(amplitude), 32768)];
      out[i] = sat(amplitude < 0 ? -code : code);
    }
  }

  TfLiteStatus run() {
    if (is("Embed")) {
      for (int i = 0; i < n; i++) {
        int id = k(0)[i];
        if (id < 0 || id >= in(1)->dims->data[0]) return kTfLiteError;
        for (int j = 0; j < w; j++) {
          L v = L(q(1)[id * w + j]) * p[3];
          if (count == 3) v += L(q(2)[i * w + j]) * p[4];
          out[i * w + j] = sat(rnd(v, 16));
        }
      }
    } else if (is("Norm") || is("Adaptive"))
      normalize(is("Adaptive"));
    else if (is("LSTM"))
      lstm();
    else if (is("Attention"))
      attention();
    else if (is("Lookup")) {
      for (int i = 0; i < n * c; i++) out[i] = q(1)[128 + q(0)[i]];
    } else if (is("Join")) {
      for (int t = 0; t < n; t++) {
        if (p[3] == 2) {
          for (int j = 0; j < c; j++) {
            int i = t * c + j;
            out[i] = sat(rnd(L(q(0)[i]) * k(2)[j] + L(q(1)[i]) * k(2)[j + c], 16));
          }
        } else if (p[3]) {
          for (int j = 0; j < c; j++) {
            L v = 0;
            for (int a = 0; a < count; a++) v += L(q(a)[t * c + j]) * p[4 + a];
            out[t * c + j] = sat(rnd(v, 16));
          }
        } else {
          int start = t * w;
          for (int a = 0; a < count; a++) {
            int cols = in(a)->dims->data[3];
            int off = in(a)->dims->data[2] == 1 ? 0 : t * cols;
            for (int j = 0; j < cols; j++) out[start++] = sat(rnd(L(q(a)[off + j]) * p[4 + a], 16));
          }
        }
      }
    } else if (is("Duration")) {
      for (int i = 0; i < n; i++) {
        int sum = 0;
        for (int j = 0; j < c; j++) sum += k(1)[128 + q(0)[i * c + j]];
        y->data.i32[i] = std::max(1, rnd(sum, 16));
      }
    } else if (is("Double")) {
      for (int i = 0; i < n * c; i++) {
        int j = i % c, o = 2 * i - j;
        I z = q(0)[i], next = i + c < n * c ? q(0)[i + c] : 0;
        auto apply = [&](I v) { return sat(rnd(L(v) * k(2)[j] + L(k(3)[j]) * 1024, 22)); };
        out[o] = apply(z * q(1)[3 * j + 1]);
        out[o + c] = apply(z * q(1)[3 * j + 2] + next * q(1)[3 * j]);
      }
    } else if (is("Repeat")) {
      for (int t = 0; t < h; t++) memcpy(out + t * w, q(0) + (t / 2) * c, c);
    } else if (is("Pad")) {
      memset(out, 0, h * w);
      memcpy(out + p[3] * w, q(0), n * c);
    } else if (is("Source"))
      source();
    else if (is("Polar")) {
      // Build integer maps once per utterance. Both sweeps are monotone.
      vector<Q> magnitude(32769), angle(129 * 129);
      int level = 0;
      for (int r = 0; r <= 32768; ++r) {
        while (level < 127 && r >= k(1)[level]) ++level;
        magnitude[r] = level;
      }
      for (int x = 0; x <= 128; ++x) {
        int bin = 0;
        for (int y = 0; y <= 128; ++y) {
          while (bin < 63 && (y << 18) > x * k(2)[bin]) ++bin;
          angle[x * 129 + y] = bin;
        }
      }
      for (int t = 0; t < n; ++t)
        for (int j = 0; j < 11; ++j) {
          int i = t * 22 + j, x = q(0)[i], y = q(0)[i + 11];
          out[i] = rnd(L(magnitude[x * x + y * y]) * k(3)[j], 16);
          int bin = angle[std::abs(x) * 129 + std::abs(y)];
          if (x < 0) bin = 127 - bin;
          out[i + 11] = y < 0 ? -bin : bin;
        }
    } else if (is("Overlap")) {
      int step = p[3];
      for (int t = 0; t < h; t++) {
        int u = (p[1] ? std::abs(t - 1) : t) + step / 2;
        int frame = u / step, m = u % step;
        for (int j = 0; j < w; j++) {
          I v = frame < n ? q(0)[frame * c + m * w + j] : 0;
          if (frame) v += q(0)[(frame - 1) * c + (m + step) * w + j];
          out[t * w + j] = sat(v + rnd(k(1)[j], 12));
        }
      }
    } else if (is("Inverse"))
      inverse();
    else
      return kTfLiteError;
    return kTfLiteOk;
  }
};
}  // namespace kitten
