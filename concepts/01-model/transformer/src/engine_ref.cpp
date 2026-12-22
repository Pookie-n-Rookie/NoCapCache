// Reference implementation: plain loops, double precision, library exp and tanh. Written to be read, not to be fast.
#include <algorithm>
#include <cmath>

#include "engine_impl.hpp"

namespace nc::detail {

namespace {

void layer_norm(const double* x, const std::vector<double>& g, const std::vector<double>& b, int d, double* y) {
  double mean = 0;
  for (int i = 0; i < d; ++i) mean += x[i];
  mean /= d;
  double var = 0;
  for (int i = 0; i < d; ++i) var += (x[i] - mean) * (x[i] - mean);
  var /= d;
  const double r = 1.0 / std::sqrt(var + 1e-5);
  for (int i = 0; i < d; ++i) y[i] = (x[i] - mean) * r * g[i] + b[i];
}

// y = W x + b with W stored [out][in]
void linear(const double* x, const std::vector<double>& W, const std::vector<double>& b, int in, int out, double* y) {
  for (int o = 0; o < out; ++o) {
    double acc = b[o];
    for (int i = 0; i < in; ++i) acc += W[static_cast<size_t>(o) * in + i] * x[i];
    y[o] = acc;
  }
}

double gelu_tanh(double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }

}  // namespace

namespace {
// Same arithmetic as quantize_group_avx2, then dequantised: what the int8 cache effectively stores.
void fake_quant(double* v, int n, int gs) {
  for (int g = 0; g < n; g += gs) {
    float mx = 0.f;
    for (int i = 0; i < gs; ++i) mx = std::max(mx, std::fabs(static_cast<float>(v[g + i])));
    if (mx == 0.f) {
      for (int i = 0; i < gs; ++i) v[g + i] = 0.0;
      continue;
    }
    const float scale = mx / 127.0f, inv = 127.0f / mx;
    for (int i = 0; i < gs; ++i) {
      long q = std::lrintf(static_cast<float>(v[g + i]) * inv);
      q = std::min(127L, std::max(-127L, q));
      v[g + i] = static_cast<double>(static_cast<float>(q) * scale);
    }
  }
}
}  // namespace

void forward_ref(const Model& m, const Token* t, size_t L, double* out_all, int group_size) {
  const Config& c = m.cfg;
  const int d = c.d;
  const int kvd = c.kvd;
  std::vector<double> x(L * d), h(d), qkv(d + 2 * kvd), q(L * d), k(L * kvd), v(L * kvd), a(L * d), tmp(d), f(c.ff), g(d);
  for (size_t i = 0; i < L; ++i)
    for (int e = 0; e < d; ++e)
      x[i * d + e] = m.embd[0][static_cast<size_t>(t[i].price) * d + e] + m.embd[1][static_cast<size_t>(t[i].size) * d + e] +
                     m.embd[2][static_cast<size_t>(t[i].dt) * d + e] + m.embd[3][static_cast<size_t>(t[i].side) * d + e];
  for (int l = 0; l < c.layers; ++l) {
    const LayerD& p = m.ld[l];
    for (size_t i = 0; i < L; ++i) {
      layer_norm(&x[i * d], p.ln1_g, p.ln1_b, d, h.data());
      linear(h.data(), p.wqkv, p.bqkv, d, d + 2 * kvd, qkv.data());
      for (int e = 0; e < d; ++e) q[i * d + e] = qkv[e];
      for (int e = 0; e < kvd; ++e) k[i * kvd + e] = qkv[d + e], v[i * kvd + e] = qkv[d + kvd + e];
      if (group_size) fake_quant(&k[i * kvd], kvd, group_size), fake_quant(&v[i * kvd], kvd, group_size);
    }
    for (size_t i = 0; i < L; ++i) {
      const size_t jlo = i + 1 > static_cast<size_t>(c.window) ? i + 1 - c.window : 0;
      for (int hh = 0; hh < c.heads; ++hh) {
        const double slope = std::pow(2.0, -8.0 * (hh + 1) / c.heads);
        const int kh = hh / (c.heads / c.kvh);  // the key/value head this query head reads
        std::vector<double> s;
        double mx = -INFINITY;
        for (size_t j = jlo; j <= i; ++j) {
          double dot = 0;
          for (int e = 0; e < c.hd; ++e) dot += q[i * d + hh * c.hd + e] * k[j * kvd + kh * c.hd + e];
          s.push_back(dot / std::sqrt(static_cast<double>(c.hd)) - slope * static_cast<double>(i - j));
          mx = std::max(mx, s.back());
        }
        double sum = 0;
        for (double& z : s) z = std::exp(z - mx), sum += z;
        for (int e = 0; e < c.hd; ++e) {
          double acc = 0;
          for (size_t j = jlo; j <= i; ++j) acc += s[j - jlo] / sum * v[j * kvd + kh * c.hd + e];
          a[i * d + hh * c.hd + e] = acc;
        }
      }
      linear(&a[i * d], p.wproj, p.bproj, d, d, tmp.data());
      for (int e = 0; e < d; ++e) x[i * d + e] += tmp[e];
      layer_norm(&x[i * d], p.ln2_g, p.ln2_b, d, h.data());
      linear(h.data(), p.w1, p.b1, d, c.ff, f.data());
      for (double& z : f) z = gelu_tanh(z);
      linear(f.data(), p.w2, p.b2, c.ff, d, tmp.data());
      for (int e = 0; e < d; ++e) x[i * d + e] += tmp[e];
    }
  }
  for (size_t i = 0; i < L; ++i) {
    layer_norm(&x[i * d], m.lnf_gd, m.lnf_bd, d, h.data());
    linear(h.data(), m.head_wd, m.head_bd, d, c.targets, &out_all[i * c.targets]);
  }
  (void)g;
}

}  // namespace nc::detail
