#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "nc/engine.hpp"
#include "../src/engine_impl.hpp"
#include "nc/test.hpp"

using namespace nc;

namespace {

struct Cfg {
  uint32_t d = 32, layers = 2, heads = 4, ff = 64, window = 128;
  double wstd = 0.5;  // spread of the random weights
};

void add(Weights& w, const std::string& name, std::vector<uint32_t> dims, std::mt19937& rng, double mean, double sd) {
  Tensor t;
  t.dims = dims;
  t.data.resize(t.numel());
  std::normal_distribution<double> g(mean, sd);
  for (auto& x : t.data) x = static_cast<float>(g(rng));
  w.tensors[name] = std::move(t);
}

Weights make_model(const Cfg& c, unsigned seed, bool zero = false) {
  std::mt19937 rng(seed);
  Weights w;
  w.model_type = kTransformer;
  w.d_model = c.d, w.n_layers = c.layers, w.n_heads = c.heads, w.d_ff = c.ff, w.window = c.window;
  w.vocab[0] = 17, w.vocab[1] = 16, w.vocab[2] = 12, w.vocab[3] = 2;
  w.y_mean = {0.9, 2.1};
  w.y_std = {0.5, 1.5};
  const double s = zero ? 0.0 : c.wstd, ls = zero ? 0.0 : 0.2;
  const uint32_t d = c.d, ff = c.ff;
  add(w, "embed.emb_price.weight", {17, d}, rng, 0, s);
  add(w, "embed.emb_size.weight", {16, d}, rng, 0, s);
  add(w, "embed.emb_dt.weight", {12, d}, rng, 0, s);
  add(w, "embed.emb_side.weight", {2, d}, rng, 0, s);
  for (uint32_t i = 0; i < c.layers; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    add(w, p + "ln1.weight", {d}, rng, zero ? 0 : 1, ls);
    add(w, p + "ln1.bias", {d}, rng, 0, ls);
    add(w, p + "qkv.weight", {3 * d, d}, rng, 0, s);
    add(w, p + "qkv.bias", {3 * d}, rng, 0, ls);
    add(w, p + "proj.weight", {d, d}, rng, 0, s);
    add(w, p + "proj.bias", {d}, rng, 0, ls);
    add(w, p + "ln2.weight", {d}, rng, zero ? 0 : 1, ls);
    add(w, p + "ln2.bias", {d}, rng, 0, ls);
    add(w, p + "fc1.weight", {ff, d}, rng, 0, s);
    add(w, p + "fc1.bias", {ff}, rng, 0, ls);
    add(w, p + "fc2.weight", {d, ff}, rng, 0, s);
    add(w, p + "fc2.bias", {d}, rng, 0, ls);
  }
  add(w, "ln_f.weight", {d}, rng, zero ? 0 : 1, ls);
  add(w, "ln_f.bias", {d}, rng, 0, ls);
  add(w, "head.weight", {2, d}, rng, 0, s);
  add(w, "head.bias", {2}, rng, 0, ls);
  if (zero) {
    w.tensors["head.bias"].data = {0.25f, -0.75f};
  }
  return w;
}

std::vector<Token> random_tokens(size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<Token> t(n);
  for (auto& x : t)
    x = Token{static_cast<uint8_t>(rng() % 17), static_cast<uint8_t>(rng() % 16), static_cast<uint8_t>(rng() % 12), static_cast<uint8_t>(rng() % 2)};
  return t;
}

bool close(float a, float b, double tol) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(static_cast<double>(b))); }

bool bits_equal(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

const Cfg kConfigs[] = {Cfg{}, Cfg{32, 2, 4, 64, 10}, Cfg{64, 3, 4, 96, 20}, Cfg{16, 1, 2, 24, 5}, Cfg{32, 2, 4, 64, 128, 2.0}};

}  // namespace

NC_TEST(avx2_matches_reference_on_many_shapes) {
  if (!avx2_available()) return;
  for (const Cfg& c : kConfigs) {
    const Weights w = make_model(c, 11);
    Engine e;
    std::string err;
    NC_CHECK(e.init(w, 300, &err));
    for (size_t L : {1, 2, 7, 8, 9, 15, 16, 17, 40, 130, 300}) {
      const auto t = random_tokens(L, static_cast<unsigned>(L));
      std::vector<float> a(L * 2), b(L * 2);
      NC_CHECK(e.forward_all(Impl::Reference, t.data(), L, a.data()));
      NC_CHECK(e.forward_all(Impl::Avx2, t.data(), L, b.data()));
      size_t bad = 0;
      for (size_t i = 0; i < L * 2; ++i) {
        if (!std::isfinite(b[i]) || !close(b[i], a[i], c.wstd > 1.5 ? 5e-3 : 2e-4)) ++bad;
      }
      if (bad) std::printf("    d=%u window=%u wstd=%g L=%zu: %zu outputs differ\n", c.d, c.window, c.wstd, L, bad);
      NC_CHECK_EQ(bad, 0u);
    }
  }
}

NC_TEST(predict_last_equals_last_row_of_forward_all_bit_for_bit) {
  for (const Cfg& c : kConfigs) {
    const Weights w = make_model(c, 5);
    Engine e;
    std::string err;
    NC_CHECK(e.init(w, 200, &err));
    for (Impl impl : {Impl::Reference, Impl::Avx2}) {
      if (impl == Impl::Avx2 && !avx2_available()) continue;
      for (size_t L : {1, 5, 8, 33, 150}) {
        const auto t = random_tokens(L, 77 + static_cast<unsigned>(L));
        std::vector<float> all(L * 2), last(2);
        NC_CHECK(e.forward_all(impl, t.data(), L, all.data()));
        NC_CHECK(e.predict_last(impl, t.data(), L, last.data()));
        NC_CHECK(bits_equal(last.data(), &all[(L - 1) * 2], 2));
      }
    }
  }
}

NC_TEST(outputs_never_depend_on_later_tokens) {
  const Weights w = make_model(Cfg{32, 2, 4, 64, 16}, 3);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 64, &err));
  for (Impl impl : {Impl::Reference, Impl::Avx2}) {
    if (impl == Impl::Avx2 && !avx2_available()) continue;
    auto t = random_tokens(50, 9);
    std::vector<float> a(100), b(100);
    NC_CHECK(e.forward_all(impl, t.data(), 50, a.data()));
    t[30].side ^= 1;
    t[30].price = static_cast<uint8_t>((t[30].price + 5) % 17);
    NC_CHECK(e.forward_all(impl, t.data(), 50, b.data()));
    NC_CHECK(bits_equal(a.data(), b.data(), 30 * 2));      // positions before 30: identical
    NC_CHECK(!bits_equal(&a[30 * 2], &b[30 * 2], 2));       // position 30 itself: different
  }
}

NC_TEST(window_edge_is_exact_for_a_one_layer_model) {
  // With one layer the reach is exactly `window` tokens: distance window-1 is seen, distance window is not.
  // Gentle weights keep attention spread out, so a seen token visibly matters (the check below demands 1e-3).
  const Weights w = make_model(Cfg{16, 1, 2, 24, 6, 0.3}, 4);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 64, &err));
  for (Impl impl : {Impl::Reference, Impl::Avx2}) {
    if (impl == Impl::Avx2 && !avx2_available()) continue;
    const auto base = random_tokens(30, 21);
    float o0[2], o1[2], o2[2];
    NC_CHECK(e.predict_last(impl, base.data(), 30, o0));
    auto t = base;
    t[29 - 5].size = static_cast<uint8_t>((t[29 - 5].size + 7) % 16);  // distance 5 = window - 1: inside
    NC_CHECK(e.predict_last(impl, t.data(), 30, o1));
    NC_CHECK(std::fabs(o0[0] - o1[0]) + std::fabs(o0[1] - o1[1]) > 1e-3);
    t = base;
    t[29 - 6].size = static_cast<uint8_t>((t[29 - 6].size + 7) % 16);  // distance 6 = window: outside
    NC_CHECK(e.predict_last(impl, t.data(), 30, o2));
    NC_CHECK(bits_equal(o0, o2, 2));
  }
}

NC_TEST(zero_weights_give_the_head_bias) {
  const Weights w = make_model(Cfg{}, 1, true);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 20, &err));
  for (Impl impl : {Impl::Reference, Impl::Avx2}) {
    if (impl == Impl::Avx2 && !avx2_available()) continue;
    const auto t = random_tokens(20, 2);
    std::vector<float> o(40);
    NC_CHECK(e.forward_all(impl, t.data(), 20, o.data()));
    for (size_t i = 0; i < 20; ++i) {
      NC_CHECK_EQ(o[i * 2], 0.25f);
      NC_CHECK_EQ(o[i * 2 + 1], -0.75f);
    }
  }
}

NC_TEST(to_real_applies_mean_and_std) {
  const Weights w = make_model(Cfg{}, 1);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  const float st[2] = {2.0f, -1.0f};
  double r[2];
  e.to_real(st, r);
  NC_CHECK(std::fabs(r[0] - (2.0 * 0.5 + 0.9)) < 1e-12);
  NC_CHECK(std::fabs(r[1] - (-1.0 * 1.5 + 2.1)) < 1e-12);
}

NC_TEST(results_do_not_depend_on_what_ran_before) {
  // Scratch memory is reused between calls; a long context followed by a short one must match a fresh engine.
  const Weights w = make_model(Cfg{}, 8);
  Engine used, fresh;
  std::string err;
  NC_CHECK(used.init(w, 300, &err));
  NC_CHECK(fresh.init(w, 300, &err));
  const auto big = random_tokens(300, 1), small = random_tokens(13, 2);
  std::vector<float> junk(600), a(26), b(26);
  if (avx2_available()) {
    NC_CHECK(used.forward_all(Impl::Avx2, big.data(), 300, junk.data()));
    NC_CHECK(used.forward_all(Impl::Avx2, small.data(), 13, a.data()));
    NC_CHECK(fresh.forward_all(Impl::Avx2, small.data(), 13, b.data()));
    NC_CHECK(bits_equal(a.data(), b.data(), 26));
    NC_CHECK(used.forward_all(Impl::Avx2, small.data(), 13, a.data()));  // and repeating gives the same bits
    NC_CHECK(bits_equal(a.data(), b.data(), 26));
  }
}

NC_TEST(bad_input_is_refused_and_nothing_is_written) {
  const Weights w = make_model(Cfg{}, 6);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 16, &err));
  auto t = random_tokens(20, 3);  // valid tokens, longer than max_len: only the length check can refuse
  for (Impl impl : {Impl::Reference, Impl::Avx2}) {
    if (impl == Impl::Avx2 && !avx2_available()) continue;
    float o[32];
    auto fresh = [&] { for (float& x : o) x = 123.f; };
    auto untouched = [&] { for (float x : o) if (x != 123.f) return false; return true; };
    fresh();
    NC_CHECK(!e.forward_all(impl, t.data(), 0, o));
    NC_CHECK(!e.forward_all(impl, t.data(), 17, o));  // longer than max_len
    NC_CHECK(!e.forward_all(impl, nullptr, 4, o));
    NC_CHECK(!e.forward_all(impl, t.data(), 4, nullptr));
    NC_CHECK(!e.predict_last(impl, t.data(), 0, o));
    NC_CHECK(!e.predict_last(impl, t.data(), 17, o));
    auto bad = t;
    bad[3].price = 17;
    NC_CHECK(!e.forward_all(impl, bad.data(), 8, o));
    bad = t, bad[0].size = 16;
    NC_CHECK(!e.forward_all(impl, bad.data(), 8, o));
    bad = t, bad[7].dt = 12;
    NC_CHECK(!e.predict_last(impl, bad.data(), 8, o));
    bad = t, bad[7].side = 2;
    NC_CHECK(!e.predict_last(impl, bad.data(), 8, o));
    bad = t, bad[12].side = 2;  // outside the range being run: not looked at
    NC_CHECK(e.forward_all(impl, bad.data(), 8, o));
    fresh();
    bad = t, bad[2].side = 9;
    NC_CHECK(!e.forward_all(impl, bad.data(), 8, o));
    NC_CHECK(untouched());
  }
}

NC_TEST(init_rejects_models_it_cannot_serve) {
  std::string err;
  Engine e;
  NC_CHECK(!e.init(make_model(Cfg{}, 1), 0, &err));
  NC_CHECK(!e.init(make_model(Cfg{}, 1), 1u << 20, &err));
  Weights gru = make_model(Cfg{}, 1);
  gru.model_type = kGru;
  NC_CHECK(!e.init(gru, 16, &err));
  NC_CHECK(!e.init(make_model(Cfg{20, 1, 2, 24, 8}, 1), 16, &err));  // d not a multiple of 8
  NC_CHECK(!e.init(make_model(Cfg{32, 1, 4, 28, 8}, 1), 16, &err));  // ff not a multiple of 8
  Weights broken = make_model(Cfg{}, 1);
  broken.tensors.erase("ln_f.bias");
  NC_CHECK(!e.init(broken, 16, &err));
  NC_CHECK_EQ(e.max_len(), 0u);  // a failed init leaves nothing half built
  Engine fresh;
  float o[2];
  const auto t = random_tokens(4, 1);
  NC_CHECK(!fresh.forward_all(Impl::Reference, t.data(), 4, o));  // not initialised
}

NC_TEST(vector_exp_and_gelu_are_accurate) {
  if (!avx2_available()) return;
  double worst_exp = 0, worst_gelu = 0;
  for (double x = -87.0; x <= 88.0; x += 0.0371) {
    const float xf = static_cast<float>(x);
    const double want = std::exp(static_cast<double>(xf));
    worst_exp = std::max(worst_exp, std::fabs(detail::exp_avx2(xf) - want) / want);
  }
  NC_CHECK(worst_exp < 3e-7);
  NC_CHECK_EQ(detail::exp_avx2(0.0f), 1.0f);
  NC_CHECK(detail::exp_avx2(-200.0f) < 1e-37f);                      // clamped, not garbage
  NC_CHECK(std::isfinite(detail::exp_avx2(200.0f)) && detail::exp_avx2(200.0f) > 1e38f);
  for (double x = -12.0; x <= 12.0; x += 0.0173) {
    const float xf = static_cast<float>(x);
    const double v = xf;
    const double want = 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
    worst_gelu = std::max(worst_gelu, std::fabs(detail::gelu_avx2(xf) - want) / std::max(1.0, std::fabs(want)));
  }
  NC_CHECK(worst_gelu < 1e-6);
  std::printf("    worst relative error: exp %.2e, gelu %.2e\n", worst_exp, worst_gelu);
}
