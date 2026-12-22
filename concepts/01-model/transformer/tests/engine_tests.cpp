#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <new>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "nc/engine.hpp"
#include "../src/engine_impl.hpp"
#include "nc/test.hpp"

using namespace nc;

// Count every heap allocation in this test program, so a test can prove that a code path makes none.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
static std::atomic<size_t> g_allocations{0};
void* operator new(std::size_t n) {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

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

// ---- streaming mode (the KV cache) ----

namespace {
// Streams `n` random tokens through the cache and checks every output against forward_all over the whole history.
size_t stream_mismatches(const Cfg& c, size_t n, unsigned seed) {
  const Weights w = make_model(c, seed);
  Engine e;
  std::string err;
  if (!e.init(w, n, &err)) return 1;
  KvCache cache;
  if (!e.make_cache(cache)) return 1;
  const auto t = random_tokens(n, seed + 100);
  std::vector<float> all(n * 2), one(2);
  if (!e.forward_all(Impl::Avx2, t.data(), n, all.data())) return 1;
  size_t bad = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!e.step(cache, t[i], one.data())) return 1;
    if (!bits_equal(one.data(), &all[i * 2], 2)) ++bad;
  }
  if (cache.tokens_seen() != n) ++bad;
  return bad;
}
}  // namespace

NC_TEST(streaming_with_a_cache_equals_full_recompute_bit_for_bit) {
  if (!avx2_available()) return;
  // Windows shorter and longer than the stream, multiples of 8 and not, one to three layers, several wraps of the ring.
  for (const Cfg& c : {Cfg{}, Cfg{32, 2, 4, 64, 10}, Cfg{32, 2, 4, 64, 12}, Cfg{64, 3, 4, 96, 20}, Cfg{16, 1, 2, 24, 5},
                       Cfg{32, 2, 4, 64, 128, 2.0}, Cfg{16, 2, 2, 24, 8}, Cfg{32, 2, 4, 64, 129}}) {
    const size_t bad = stream_mismatches(c, 700, 3);
    if (bad) std::printf("    d=%u layers=%u window=%u: %zu of 700 outputs differ\n", c.d, c.layers, c.window, bad);
    NC_CHECK_EQ(bad, 0u);
  }
}

NC_TEST(cache_memory_is_what_the_arithmetic_says) {
  const Weights w = make_model(Cfg{}, 1);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  KvCache c;
  NC_CHECK(!c.valid());
  NC_CHECK_EQ(c.bytes(), 0u);
  NC_CHECK(e.make_cache(c));
  // 2 layers x (keys + values) x 128 slots x 32 values x 4 bytes
  NC_CHECK_EQ(c.bytes(), static_cast<size_t>(2 * 2 * 128 * 32 * 4));
  const Weights w10 = make_model(Cfg{32, 2, 4, 64, 10}, 1);
  Engine e10;
  NC_CHECK(e10.init(w10, 8, &err));
  KvCache c10;
  NC_CHECK(e10.make_cache(c10));
  NC_CHECK_EQ(c10.bytes(), static_cast<size_t>(2 * 2 * 16 * 32 * 4));  // window 10 rounds up to 16 slots
}

NC_TEST(stepping_allocates_nothing) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 2);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 16, &err));
  KvCache cache;
  NC_CHECK(e.make_cache(cache));
  const auto t = random_tokens(500, 4);
  float out[2];
  NC_CHECK(e.step(cache, t[0], out));  // warm up
  const size_t before = g_allocations.load();
  for (size_t i = 1; i < t.size(); ++i) NC_CHECK(e.step(cache, t[i], out));
  NC_CHECK_EQ(g_allocations.load() - before, 0u);
}

NC_TEST(many_instruments_do_not_disturb_each_other) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{32, 2, 4, 64, 16}, 5);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  constexpr int kN = 5;
  KvCache caches[kN], solo[kN];
  std::vector<Token> streams[kN];
  for (int k = 0; k < kN; ++k) {
    NC_CHECK(e.make_cache(caches[k]));
    NC_CHECK(e.make_cache(solo[k]));
    streams[k] = random_tokens(90, 50 + k);
  }
  std::vector<float> want[kN];
  for (int k = 0; k < kN; ++k)
    for (const Token& tk : streams[k]) {
      float o[2];
      NC_CHECK(e.step(solo[k], tk, o));
      want[k].insert(want[k].end(), o, o + 2);
    }
  std::mt19937 rng(1);
  size_t pos[kN] = {};
  size_t bad = 0, left = kN * 90;
  while (left) {  // trades from different instruments arrive in a random interleaving
    const int k = static_cast<int>(rng() % kN);
    if (pos[k] == 90) continue;
    float o[2];
    NC_CHECK(e.step(caches[k], streams[k][pos[k]], o));
    if (!bits_equal(o, &want[k][pos[k] * 2], 2)) ++bad;
    ++pos[k], --left;
  }
  NC_CHECK_EQ(bad, 0u);
}

NC_TEST(reset_starts_a_new_history) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{32, 2, 4, 64, 16}, 6);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  KvCache a, b;
  NC_CHECK(e.make_cache(a));
  NC_CHECK(e.make_cache(b));
  const auto first = random_tokens(60, 1), second = random_tokens(40, 2);
  float o[2], p[2];
  for (const Token& t : first) NC_CHECK(e.step(a, t, o));
  a.reset();
  NC_CHECK_EQ(a.tokens_seen(), 0u);
  for (const Token& t : second) {
    NC_CHECK(e.step(a, t, o));
    NC_CHECK(e.step(b, t, p));
    NC_CHECK(bits_equal(o, p, 2));
  }
}

NC_TEST(refused_steps_leave_the_cache_alone) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{32, 2, 4, 64, 16}, 7);
  Engine e, other;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  NC_CHECK(other.init(w, 8, &err));
  KvCache good, ref, foreign, unmade;
  NC_CHECK(e.make_cache(good));
  NC_CHECK(e.make_cache(ref));
  NC_CHECK(other.make_cache(foreign));
  const auto t = random_tokens(40, 8);
  float o[2] = {123.f, 123.f}, p[2];
  for (size_t i = 0; i < t.size(); ++i) {
    if (i % 7 == 3) {
      Token bad = t[i];
      bad.price = 17;
      o[0] = o[1] = 123.f;
      NC_CHECK(!e.step(good, bad, o));
      NC_CHECK(o[0] == 123.f && o[1] == 123.f);
      bad = t[i], bad.side = 2;
      NC_CHECK(!e.step(good, bad, o));
      NC_CHECK(!e.step(good, t[i], nullptr));
      NC_CHECK(!e.step(foreign, t[i], o));  // a cache made by a different engine
      NC_CHECK(!e.step(unmade, t[i], o));
    }
    NC_CHECK(e.step(good, t[i], o));
    NC_CHECK(e.step(ref, t[i], p));
    NC_CHECK(bits_equal(o, p, 2));
  }
  NC_CHECK_EQ(good.tokens_seen(), t.size());
}

// ---- int8 cache ----

namespace {
const CacheFormat kInt8Formats[] = {CacheFormat::Int8PerHead, CacheFormat::Int8PerToken};

struct DiffStats {
  double median = 0, p90 = 0, worst = 0;
};

// Streams tokens through an int8 cache and compares each output with the fake-quantised double reference.
// The two quantise the same numbers, but the reference computes them in double and the engine in float, so once in a
// great while a value sitting exactly on a rounding boundary lands one level apart; that shows up as a few outputs
// with a larger difference, which is why the test looks at the distribution and not only the maximum.
DiffStats int8_vs_reference(const Cfg& c, CacheFormat fmt, size_t n, unsigned seed) {
  const Weights w = make_model(c, seed);
  Engine e;
  std::string err;
  if (!e.init(w, n, &err)) return {1e9, 1e9, 1e9};
  KvCache cache;
  if (!e.make_cache(cache, fmt)) return {1e9, 1e9, 1e9};
  const auto t = random_tokens(n, seed + 7);
  std::vector<float> want(n * 2), got(2);
  if (!e.forward_fake_quant(fmt, t.data(), n, want.data())) return {1e9, 1e9, 1e9};
  std::vector<double> d;
  for (size_t i = 0; i < n; ++i) {
    if (!e.step(cache, t[i], got.data())) return {1e9, 1e9, 1e9};
    for (int k = 0; k < 2; ++k) d.push_back(std::fabs(got[k] - want[i * 2 + k]) / std::max(1.0, std::fabs((double)want[i * 2 + k])));
  }
  std::sort(d.begin(), d.end());
  return {d[d.size() / 2], d[d.size() * 90 / 100], d.back()};
}
}  // namespace

NC_TEST(quantizer_hand_cases) {
  if (!avx2_available()) return;
  int8_t q[32];
  float s;
  float zeros[8] = {};
  detail::quantize_group_avx2(zeros, 8, q, &s);
  NC_CHECK_EQ(s, 0.0f);
  for (int i = 0; i < 8; ++i) NC_CHECK_EQ(static_cast<int>(q[i]), 0);
  // max element maps to +-127, zero stays zero, signs kept
  float a[8] = {127.0f, -127.0f, 63.5f, -63.5f, 0.0f, 1.0f, -1.0f, 0.4f};
  detail::quantize_group_avx2(a, 8, q, &s);
  NC_CHECK(std::fabs(s - 1.0f) < 1e-7f);
  const int want[8] = {127, -127, 64, -64, 0, 1, -1, 0};  // 63.5 rounds to even (64), -63.5 to -64
  for (int i = 0; i < 8; ++i) NC_CHECK_EQ(static_cast<int>(q[i]), want[i]);
  // ties go to even: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2 (scale 1 because the largest value is 127)
  float b[8] = {127.0f, 0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f, 3.5f};
  detail::quantize_group_avx2(b, 8, q, &s);
  const int want2[8] = {127, 0, 2, 2, 0, -2, -2, 4};
  for (int i = 0; i < 8; ++i) NC_CHECK_EQ(static_cast<int>(q[i]), want2[i]);
  // a negative maximum, and 32 values at once
  float c[32];
  for (int i = 0; i < 32; ++i) c[i] = (i == 17 ? -254.0f : static_cast<float>(i) - 10.0f);
  detail::quantize_group_avx2(c, 32, q, &s);
  NC_CHECK(std::fabs(s - 2.0f) < 1e-6f);
  NC_CHECK_EQ(static_cast<int>(q[17]), -127);
  NC_CHECK_EQ(static_cast<int>(q[0]), -5);   // -10 / 2
  NC_CHECK_EQ(static_cast<int>(q[31]), 10);  // 21 / 2 = 10.5 is a tie: round to even gives 10
}

NC_TEST(quantizer_error_is_at_most_half_a_step) {
  if (!avx2_available()) return;
  std::mt19937 rng(5);
  std::normal_distribution<float> g(0.f, 3.f);
  for (int round = 0; round < 500; ++round) {
    float x[32];
    for (float& v : x) v = g(rng);
    for (int n : {8, 32}) {
      int8_t q[32];
      float s;
      detail::quantize_group_avx2(x, n, q, &s);
      float mx = 0;
      for (int i = 0; i < n; ++i) mx = std::max(mx, std::fabs(x[i]));
      NC_CHECK(std::fabs(s - mx / 127.0f) <= 1e-6f * mx);
      for (int i = 0; i < n; ++i) {
        NC_CHECK(q[i] >= -127 && q[i] <= 127);
        NC_CHECK(std::fabs(x[i] - q[i] * s) <= 0.5f * s * 1.0001f + 1e-7f);
      }
    }
  }
}

NC_TEST(int8_cache_matches_fake_quantised_reference) {
  if (!avx2_available()) return;
  for (CacheFormat fmt : kInt8Formats)
    for (const Cfg& c : {Cfg{}, Cfg{32, 2, 4, 64, 10}, Cfg{64, 3, 4, 96, 20}, Cfg{16, 1, 2, 24, 5}, Cfg{32, 2, 4, 64, 129}}) {
      const DiffStats st = int8_vs_reference(c, fmt, 500, 9);
      NC_CHECK(st.median < 2e-5);
      NC_CHECK(st.p90 < 2e-2);  // loose on purpose: see the note above about rare rounding-boundary flips
    }
}

NC_TEST(int8_cache_is_close_to_the_exact_cache_but_not_equal) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{32, 2, 4, 64, 64, 0.3}, 12);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  const auto t = random_tokens(400, 6);
  for (CacheFormat fmt : kInt8Formats) {
    KvCache exact, small;
    NC_CHECK(e.make_cache(exact));
    NC_CHECK(e.make_cache(small, fmt));
    double sum = 0, worst = 0;
    bool any_difference = false;
    for (const Token& tk : t) {
      float a[2], b[2];
      NC_CHECK(e.step(exact, tk, a));
      NC_CHECK(e.step(small, tk, b));
      for (int k = 0; k < 2; ++k) {
        const double dd = std::fabs(a[k] - b[k]);
        sum += dd, worst = std::max(worst, dd);
        any_difference |= a[k] != b[k];
      }
    }
    NC_CHECK(any_difference);          // it really is quantised
    NC_CHECK(worst < 0.3);             // and the drift stays bounded (real accuracy is measured on the trained model)
    NC_CHECK(sum / (2.0 * t.size()) < 0.03);
  }
}

NC_TEST(int8_cache_memory_is_what_the_arithmetic_says) {
  const Weights w = make_model(Cfg{}, 1);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  KvCache fp, head, tok;
  NC_CHECK(e.make_cache(fp, CacheFormat::Fp32));
  NC_CHECK(e.make_cache(head, CacheFormat::Int8PerHead));
  NC_CHECK(e.make_cache(tok, CacheFormat::Int8PerToken));
  NC_CHECK(fp.format() == CacheFormat::Fp32 && head.format() == CacheFormat::Int8PerHead && tok.format() == CacheFormat::Int8PerToken);
  NC_CHECK_EQ(fp.bytes(), static_cast<size_t>(65536));
  // 2 layers x 2 (keys, values) x [128 slots x 32 bytes + 128 slots x scales x 4 bytes]
  NC_CHECK_EQ(head.bytes(), static_cast<size_t>(2 * 2 * (128 * 32 + 128 * 4 * 4)));  // 4 heads -> 4 scales per trade
  NC_CHECK_EQ(tok.bytes(), static_cast<size_t>(2 * 2 * (128 * 32 + 128 * 1 * 4)));   // one scale per trade
}

NC_TEST(int8_stepping_allocates_nothing_and_survives_wraps) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{32, 2, 4, 64, 32}, 4);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  for (CacheFormat fmt : kInt8Formats) {
    KvCache c;
    NC_CHECK(e.make_cache(c, fmt));
    const auto t = random_tokens(1000, 3);
    float o[2];
    NC_CHECK(e.step(c, t[0], o));
    const size_t before = g_allocations.load();
    for (size_t i = 1; i < t.size(); ++i) {
      NC_CHECK(e.step(c, t[i], o));
      NC_CHECK(std::isfinite(o[0]) && std::isfinite(o[1]));
    }
    NC_CHECK_EQ(g_allocations.load() - before, 0u);
  }
}
