// Float kernels for the pinned KittenTTS graph: everything that is not a
// convolution. Tensors are [1, 1, time, channels]. Shared by TFLite and WASM.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "simd.h"
#include "tensorflow/lite/core/c/common.h"

namespace kitten {
using I = int32_t;
using std::vector;

// Deterministic excitation noise: indices into a table of 4096 normal samples.
struct Noise {
  uint32_t state = 42;
  int next() {
    state = state * 1664525u + 1013904223u;
    return state >> 20;
  }
};

struct Kernel {
  TfLiteContext* ctx;
  TfLiteNode* node;
  TfLiteTensor* y;
  const I* p;
  const char* name;
  int count, n, c, h, w;
  float* out;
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
        out(y->data.f) {}
  TfLiteTensor* in(int i) const { return ctx->tensors + node->inputs->data[i]; }
  const float* q(int i) const { return in(i)->data.f; }
  float arg(int i) const {
    float v;
    memcpy(&v, p + 3 + i, 4);
    return v;
  }
  bool is(const char* s) const { return !strcmp(s, name); }
  TfLiteStatus prepare() {
    if (h <= 0 || w <= 0 || h > 5000000) return kTfLiteError;
    auto dims = TfLiteIntArrayCreate(4);
    dims->data[0] = dims->data[1] = 1;
    dims->data[2] = h;
    dims->data[3] = w;
    return ctx->ResizeTensor(ctx, y, dims);
  }

  // Layer normalization over channels, always a multiple of four. y = leaky((x - mean) / std * a + b).
  // Style modulation, when present, holds [gain - 1, offset] for the whole clip.
  void norm() {
    const float eps = arg(0), slope = arg(1);
    const bool styled = is("StyleNorm");
    const float *a = q(1), *b = styled ? a + c : q(2);
    for (int t = 0; t < n; t++) {
      const float* x = q(0) + t * c;
      V s{}, d{};
      lanes(c, [&](int j, auto l) { s += l.get(x + j); });
      const float mean = sum(s) / c;
      lanes(c, [&](int j, auto l) {
        V v = l.get(x + j) - mean;
        d += v * v;
      });
      const float inv = 1 / std::sqrt(sum(d) / c + eps);
      lanes(c, [&](int j, auto l) {
        V g = l.get(a + j) + (styled ? 1.0f : 0.0f);
        V v = (l.get(x + j) - mean) * inv * g + l.get(b + j);
        l.put(out + t * c + j, pick(v < 0.0f, v * slope, v));
      });
    }
  }
  // Mask of the first n lanes.
  static VI tail(int n) { return VI{n > 0, n > 1, n > 2, n > 3} != 0; }

  // Instance normalization over time, fixed affine, style, then an activation:
  // Snake x + sin(ax)^2 / a when alpha is present, leaky ReLU otherwise.
  void adaptive() {
    const float eps = arg(0), slope = arg(1);
    const bool snake = p[5], affine = p[6];
    const int pad = (c + 3) & ~3;
    vector<float> buf(pad * 6);
    float *mid = buf.data(), *s1 = mid + pad, *s2 = s1 + pad, *gain = s2 + pad, *bias = gain + pad,
          *inv = bias + pad;
    const float* x = q(0);
    // Center on a coarse mean first. One pass then gives both moments
    // without cancellation, even for long clips with a large offset.
    const int stride = std::max(1, n / 64);
    int seen = 0;
    for (int t = 0; t < n; t += stride, seen++)
      lanes(c, [&](int j, auto l) { store(mid + j, load(mid + j) + l.get(x + t * c + j)); });
    for (int j = 0; j < c; j++) mid[j] /= seen;
    // A few rows at a time, so that they stay in the cache for all channels.
    for (int from = 0; from < n; from += 64) {
      const int to = std::min(from + 64, n);
      lanes(c, [&](int j, auto l) {
        const V m = load(mid + j);
        V a{}, b{}, a2{}, b2{};
        const float* r = x + from * c + j;
        int t = from;
        for (; t + 2 <= to; t += 2, r += 2 * c) {
          V u = l.get(r) - m, v = l.get(r + c) - m;
          a += u;
          b += v;
          a2 = madd(u, u, a2);
          b2 = madd(v, v, b2);
        }
        if (t < to) {
          V u = l.get(r) - m;
          a += u;
          a2 = madd(u, u, a2);
        }
        store(s1 + j, load(s1 + j) + (a + b));
        store(s2 + j, load(s2 + j) + (a2 + b2));
      });
    }
    const float *style = q(1), *alpha = snake ? q(count - 1) : nullptr;
    for (int j = 0; j < c; j++) {
      const float d = s1[j] / n, mean = mid[j] + d;
      const float g = 1 + style[j], a = affine ? q(2)[j] : 1, b = affine ? q(3)[j] : 0;
      gain[j] = a * g / std::sqrt(std::max(0.0f, s2[j] / n - d * d) + eps);
      bias[j] = b * g + style[c + j] - mean * gain[j];
      if (snake) inv[j] = 1 / alpha[j];
    }
    for (int t = 0; t < n; t++) {
      const float* r = x + t * c;
      float* o = out + t * c;
      if (snake)
        lanes(c, [&](int j, auto l) {
          V v = madd(l.get(r + j), load(gain + j), load(bias + j));
          l.put(o + j, madd(sin2(v * l.get(alpha + j)), load(inv + j), v));
        });
      else
        lanes(c, [&](int j, auto l) {
          V v = l.get(r + j) * load(gain + j) + load(bias + j);
          l.put(o + j, pick(v < 0.0f, v * slope, v));
        });
    }
  }

  // x * m for a matrix packed in panels of 16 columns.
  static void project(const float* x, const float* panels, int rows, int cols, float* o) {
    for (int k = 0; k < cols; k += 16, panels += rows * 16) {
      V a = load(o + k), b = load(o + k + 4), d = load(o + k + 8), e = load(o + k + 12);
      for (int j = 0; j < rows; j++) {
        const V s = splat(x[j]);
        const float* m = panels + j * 16;
        a += s * load(m);
        b += s * load(m + 4);
        d += s * load(m + 8);
        e += s * load(m + 12);
      }
      store(o + k, a);
      store(o + k + 4, b);
      store(o + k + 8, d);
      store(o + k + 12, e);
    }
  }

  void lstm() {
    // ONNX gate order IOFC. A convolution has projected all input frames.
    vector<float> panels(512 * 128);
    for (int d = 0; d < 2; d++) {
      const float* r = q(1) + d * 512 * 128;
      for (int l = 0; l < 512; l++)
        for (int j = 0; j < 128; j++) panels[(l / 16) * 16 * 128 + j * 16 + l % 16] = r[l * 128 + j];
      float prev[128] = {}, cell[128] = {}, g[512];
      for (int step = 0; step < n; step++) {
        const int t = d ? n - 1 - step : step;
        memcpy(g, q(0) + t * 1024 + d * 512, sizeof g);
        project(prev, panels.data(), 128, 512, g);
        for (int j = 0; j < 128; j += 4) {
          V v = load(cell + j) * sigmoid(load(g + 256 + j)) + sigmoid(load(g + j)) * tanh(load(g + 384 + j));
          store(cell + j, v);
          store(prev + j, tanh(v) * sigmoid(load(g + 128 + j)));
        }
        memcpy(out + t * 256 + d * 128, prev, sizeof prev);
      }
    }
  }

  void attention() {
    const int cols = (n + 15) & ~15;
    vector<float> keys(64 * cols), score(cols);
    for (int head = 0; head < 12; head++) {
      const int base = 64 * head;
      std::fill(keys.begin(), keys.end(), 0);
      for (int t = 0; t < n; t++)
        for (int j = 0; j < 64; j++) keys[(t / 16) * 16 * 64 + j * 16 + t % 16] = q(1)[t * c + base + j];
      for (int i = 0; i < n; i++) {
        std::fill(score.begin(), score.end(), 0);
        project(q(0) + i * c + base, keys.data(), 64, cols, score.data());
        const float best = *std::max_element(score.begin(), score.begin() + n);
        V total{};
        lanes(n, [&](int t, auto l) {
          V v = exp((l.get(score.data() + t) - best) * 0.125f);
          if (t + 4 > n) v = pick(tail(n - t), v, V{});
          total += v;
          store(score.data() + t, v);
        });
        const float inv = 1 / sum(total);
        float* o = out + i * c + base;
        for (int k = 0; k < 64; k += 16) {
          V a{}, b{}, d{}, e{};
          const float* m = q(2) + base + k;
          for (int t = 0; t < n; t++, m += c) {
            const V s = splat(score[t] * inv);
            a += s * load(m);
            b += s * load(m + 4);
            d += s * load(m + 8);
            e += s * load(m + 12);
          }
          store(o + k, a);
          store(o + k + 4, b);
          store(o + k + 8, d);
          store(o + k + 12, e);
        }
      }
    }
  }

  void source() {
    // Nine sine harmonics of f0 plus noise, projected to one channel. The
    // phase follows the reference: accumulate in double, interpolate in float.
    const int size = n * 300, H = 9;
    const float *harmonic = q(1), *weight = q(2), *normal = q(3), bias = q(4)[0];
    vector<float> phase(n * H);
    for (int j = 0; j < H; j++) {
      double acc = 0;
      for (int t = 0; t < n; t++) {
        const float turns = q(0)[t] * harmonic[j] / 24000.0f;
        acc += turns - std::floor(turns);
        phase[t * H + j] = float(acc) * 6.2831853071795864f * 300.0f;
      }
    }
    Noise noise;
    float* o = out + 10;
    for (int i = 0; i < size; i++) {
      const float pos = std::max((i + 0.5f) * 0.0033333333333f - 0.5f, 0.0f);
      const int t = pos;
      const float r = pos - t, z = normal[noise.next()];
      float v = z * 0.03333333507180214f;
      if (q(0)[i / 300] > 10) {
        const float *a = &phase[t * H], *b = &phase[std::min(t + 1, n - 1) * H];
        float s[12] = {}, m[12] = {};
        for (int j = 0; j < H; j++) {
          // Reduce the long phase in double before the float sine.
          const double turn = (a[j] * (1 - r) + b[j] * r) * 0.15915494309189533577;
          s[j] = (turn - __builtin_rint(turn)) * 6.283185307179586;
          m[j] = weight[j];
        }
        V acc{};
        for (int j = 0; j < 12; j += 4) acc += sin(load(s + j)) * load(m + j);
        v = sum(acc) * 0.1f + z * 0.003f;
      }
      o[i] = v + bias;
    }
    lanes(size, [&](int i, auto l) { l.put(o + i, tanh(l.get(o + i))); });
    for (int i = 0; i < 10; i++) {  // reflect padding
      out[i] = out[20 - i];
      out[h - 1 - i] = out[h - 21 + i];
    }
  }

  void polar() {
    for (int i = 0; i < n * 22; i += 22)
      for (int j = 0; j < 11; j++) {
        const float re = q(0)[i + j], im = q(0)[i + 11 + j];
        out[i + j] = std::sqrt(re * re + im * im);
        out[i + 11 + j] = std::atan2(im, re);
      }
  }

  void inverse() {
    // iSTFT: 20-sample window, hop 5, trim ten samples from each side.
    float acc[20] = {};
    for (int t = 0; t < n + 3; t++) {
      if (t < n) {
        const float* x = q(0) + t * 22;
        float bins[24], mag[12], angle[12];
        lanes(11, [&](int j, auto l) {
          store(mag + j, exp(l.get(x + j)));
          store(angle + j, sin(l.get(x + 11 + j)));
        });
        for (int j = 0; j < 12; j += 4) {
          const V a = load(angle + j), half = sin(a * 0.5f);
          store(bins + 12 + j, load(mag + j) * sin(a));
          store(bins + j, load(mag + j) * (1.0f - 2.0f * half * half));
        }
        for (int k = 0; k < 20; k += 4) {
          V v = load(acc + k);
          for (int j = 0; j < 22; j++) v += bins[j < 11 ? j : j + 1] * load(q(1) + j * 20 + k);
          store(acc + k, v);
        }
      }
      // No later frame reaches the first five samples.
      for (int k = 0; k < 5; k++) {
        const int at = t * 5 + k;
        if (at < 10 || at >= h + 10) continue;
        float env = 0;
        for (int m = k; m < 20; m += 5)
          if (at >= m && at - m < n * 5) env += q(2)[m];
        out[at - 10] = acc[k] / env;
      }
      memmove(acc, acc + 5, 60);
      memset(acc + 15, 0, 20);
    }
  }

  // Sum the two overlapping halves of a transposed convolution, for the input
  // rows [from, to) of n + 1. z starts at row base. The second stage has one
  // reflected row on the left.
  [[gnu::noinline]] void overlap(const float* z, int base, int from, int to) {
    const int step = p[3], extra = p[1];
    const float* b = q(1);
    for (int t = std::max(from * step - step / 2, 0); t < std::min(to * step - step / 2, n * step); t++) {
      const int u = t + step / 2, frame = u / step, m = u % step;
      const float* now = frame < n ? z + (frame - base) * c + m * w : nullptr;
      const float* before = frame ? z + (frame - 1 - base) * c + (m + step) * w : nullptr;
      float* o = out + (t + extra) * w;
      lanes(w, [&](int j, auto l) {
        V v = l.get(b + j);
        if (now) v += l.get(now + j);
        if (before) v += l.get(before + j);
        l.put(o + j, v);
      });
      if (extra && t == 1) memcpy(out, o, w * 4);
    }
  }

  [[gnu::noinline]] TfLiteStatus run() {
    if (is("Embed")) {
      for (int i = 0; i < n; i++) {
        const int id = in(0)->data.i32[i];
        if (id < 0 || id >= in(1)->dims->data[0]) return kTfLiteError;
        for (int j = 0; j < w; j++) {
          out[i * w + j] = q(1)[id * w + j];
          if (count == 4) out[i * w + j] += q(2)[i * w + j] + q(3)[j];
        }
      }
    } else if (is("Norm") || is("StyleNorm")) {
      norm();
    } else if (is("Adaptive")) {
      adaptive();
    } else if (is("LSTM")) {
      lstm();
    } else if (is("Attention")) {
      attention();
    } else if (is("Leaky")) {
      const float slope = arg(0);
      lanes(n * c, [&](int i, auto l) {
        V v = l.get(q(0) + i);
        l.put(out + i, pick(v < 0.0f, v * slope, v));
      });
    } else if (is("Gelu")) {
      lanes(n * c, [&](int i, auto l) {
        V v = l.get(q(0) + i);
        l.put(out + i, 0.5f * v * (1.0f + tanh(0.7978845608f * (v + 0.044715f * v * v * v))));
      });
    } else if (is("Add")) {
      const float gain = arg(0);
      const float *a = q(0), *b = q(1);
      lanes(n * c, [&](int i, auto l) { l.put(out + i, (l.get(a + i) + l.get(b + i)) * gain); });
    } else if (is("Concat")) {
      for (int t = 0, at = 0; t < n; t++)
        for (int a = 0; a < count; a++) {
          const int cols = in(a)->dims->data[3];
          memcpy(out + at, q(a) + (in(a)->dims->data[2] == 1 ? 0 : t * cols), cols * 4);
          at += cols;
        }
    } else if (is("Duration")) {
      for (int i = 0; i < n; i++) {
        V v{};
        lanes(c, [&](int j, auto l) {
          V s = sigmoid(l.get(q(0) + i * c + j));
          v += j + 4 <= c ? s : pick(tail(c - j), s, V{});
        });
        y->data.i32[i] = std::max(1.0f, __builtin_rintf(sum(v) / arg(0)));
      }
    } else if (is("Double")) {
      // Depthwise transposed convolution, kernel 3, stride 2.
      const float *k = q(1), *b = q(2);
      for (int t = 0; t < n; t++)
        for (int j = 0; j < c; j++) {
          const float z = q(0)[t * c + j], next = t + 1 < n ? q(0)[(t + 1) * c + j] : 0;
          out[2 * t * c + j] = z * k[3 * j + 1] + b[j];
          out[(2 * t + 1) * c + j] = z * k[3 * j + 2] + next * k[3 * j] + b[j];
        }
    } else if (is("Repeat")) {
      for (int t = 0; t < h; t++) memcpy(out + t * w, q(0) + (t / 2) * c, c * 4);
    } else if (is("Pad")) {
      memset(out, 0, size_t(h) * w * 4);
      memcpy(out + p[3] * w, q(0), size_t(n) * c * 4);
    } else if (is("Source")) {
      source();
    } else if (is("Polar")) {
      polar();
    } else if (is("Overlap")) {
      overlap(q(0), 0, 0, n + 1);
    } else if (is("Inverse")) {
      inverse();
    } else {
      return kTfLiteError;
    }
    return kTfLiteOk;
  }
};
}  // namespace kitten
