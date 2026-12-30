// Every form of Conv against a plain loop in double precision.
#include "../runtime/kitten/conv.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace kitten;
using std::vector;

int main() {
  std::mt19937 random(7);
  std::normal_distribution<float> normal;
  int failed = 0, checked = 0;
  // in, out, taps, stride, dilation. Unstrided ones are padded to equal length.
  const int shapes[][5] = {{48, 48, 3, 1, 1},  {48, 48, 3, 1, 5},   {96, 96, 7, 1, 3},   {48, 48, 11, 1, 1},
                           {48, 48, 11, 1, 5}, {48, 22, 7, 1, 1},   {256, 256, 5, 1, 1}, {22, 96, 12, 6, 1},
                           {1, 22, 20, 5, 1},  {258, 192, 1, 1, 1}, {128, 1, 1, 1, 1},   {7, 5, 3, 1, 1},
                           {5, 5, 3, 1, 1},    {1, 1, 3, 2, 1}};
  for (auto [in, out, taps, stride, dilation] : shapes)
    for (int n : {1, 2, 3, 5, 19, 20, 97, 161, 400})
      for (bool integers : {true, false}) {
        if (stride > 1 && n < taps) continue;
        if (!integers && taps > 1 && stride == 1) continue;  // not in the model
        Conv c{in, out, taps, stride, dilation};
        c.pad = stride == 1 ? (taps - 1) / 2 * dilation : 0;
        const int rows = stride == 1 ? n : (n - taps) / stride + 1, width = taps * in;
        vector<float> x(n * in), bias(out), scale(out), weights(size_t(c.panels()) * Conv::kPanel * width);
        vector<int8_t> codes(weights.size());
        vector<double> w(size_t(out) * width);
        for (auto& v : x) v = normal(random);
        for (auto& v : bias) v = normal(random);
        for (auto& v : scale) v = std::exp(normal(random)) / 100;
        for (int k = 0; k < out; k++)
          for (int i = 0; i < width; i++) {
            const size_t at = (size_t(k / Conv::kPanel) * width + i) * Conv::kPanel + k % Conv::kPanel;
            codes[at] = std::clamp(40 * normal(random), -127.f, 127.f);
            weights[at] = scale[k] * codes[at];
            w[size_t(k) * width + i] = weights[at];
          }
        c.bias = bias.data();
        if (integers) {
          c.codes = codes.data();
          c.scale = scale.data();
          c.scales = out;
        } else {
          c.weights = weights.data();
        }
        vector<double> want(size_t(rows) * out);
        double peak = 0;
        for (int t = 0; t < rows; t++)
          for (int k = 0; k < out; k++) {
            double v = bias[k];
            for (int j = 0; j < taps; j++) {
              const int row = t * stride - c.pad + j * dilation;
              for (int i = 0; row >= 0 && row < n && i < in; i++)
                v += w[(size_t(k) * taps + j) * in + i] * x[size_t(row) * in + i];
            }
            want[size_t(t) * out + k] = v;
            peak = std::max(peak, std::fabs(v));
          }
        for (bool inplace : {false, true}) {
          if (inplace && !c.inplace()) continue;
          vector<float> y = x, temp(c.scratch());
          if (!inplace) y.assign(want.size(), 12345);
          double worst = c.rows(n) == rows ? 0 : INFINITY;
          if (!worst) c.run(inplace ? y.data() : x.data(), n, y.data(), temp.data());
          for (size_t i = 0; i < want.size(); i++) worst = std::max(worst, std::fabs(y[i] - want[i]));
          checked++;
          if (worst < 2e-5 * peak) continue;
          printf(
              "in %d out %d taps %d stride %d dilation %d rows %d integers %d in place %d: error %g of %g\n",
              in, out, taps, stride, dilation, n, integers, inplace, worst, peak);
          failed++;
        }
      }
  printf("%d convolutions checked, %d wrong\n", checked, failed);
  return failed != 0;
}
