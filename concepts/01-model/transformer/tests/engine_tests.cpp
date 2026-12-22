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
  uint32_t kvh = 0;   // key/value heads (0: one per query head, the ordinary model)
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
  const uint32_t qkv_rows = d + 2 * (c.kvh ? c.kvh : c.heads) * (d / c.heads);
  add(w, "embed.emb_price.weight", {17, d}, rng, 0, s);
  add(w, "embed.emb_size.weight", {16, d}, rng, 0, s);
  add(w, "embed.emb_dt.weight", {12, d}, rng, 0, s);
  add(w, "embed.emb_side.weight", {2, d}, rng, 0, s);
  for (uint32_t i = 0; i < c.layers; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    add(w, p + "ln1.weight", {d}, rng, zero ? 0 : 1, ls);
    add(w, p + "ln1.bias", {d}, rng, 0, ls);
    add(w, p + "qkv.weight", {qkv_rows, d}, rng, 0, s);
    add(w, p + "qkv.bias", {qkv_rows}, rng, 0, ls);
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

// ---- paged cache (the page pool) ----

namespace {

const CacheFormat kFormats[] = {CacheFormat::Fp32, CacheFormat::Int8PerHead, CacheFormat::Int8PerToken};

// A pool of exactly the right page size for this engine.
bool make_pool(const Engine& e, CacheFormat f, size_t page_slots, size_t n_pages, PagePool& pool) {
  size_t b = 0;
  return e.page_bytes(f, page_slots, &b) && pool.init(b, n_pages, nullptr);
}

size_t ceil_div(size_t a, size_t b) { return (a + b - 1) / b; }

}  // namespace

NC_TEST(paged_cache_equals_the_flat_cache_bit_for_bit) {
  if (!avx2_available()) return;
  // Every format, several page sizes (one page per window up to many small pages), windows that are and are not a
  // multiple of the page size, several wraps of the ring. Any difference in a bit is a bug in the page arithmetic.
  for (const Cfg& c : {Cfg{}, Cfg{32, 2, 4, 64, 10}, Cfg{64, 3, 4, 96, 20}, Cfg{16, 1, 2, 24, 5}, Cfg{32, 2, 4, 64, 129}}) {
    const Weights w = make_model(c, 21);
    Engine e;
    std::string err;
    NC_CHECK(e.init(w, 16, &err));
    const auto t = random_tokens(500, 4);
    for (CacheFormat f : kFormats) {
      for (size_t P : {8, 16, 32, 64, 128}) {
        auto poolp = std::make_shared<PagePool>();
        PagePool& pool = *poolp;
        if (ceil_div(c.window, P) > 64) continue;
        NC_CHECK(make_pool(e, f, P, 64, pool));
        KvCache flat;
        PagedCache paged;
        NC_CHECK(e.make_cache(flat, f));
        NC_CHECK(e.make_paged_cache(paged, poolp, f, P));
        size_t bad = 0;
        for (size_t i = 0; i < t.size(); ++i) {
          float a[2], b[2];
          NC_CHECK(e.step(flat, t[i], a));
          NC_CHECK(e.step(paged, t[i], b));
          if (!bits_equal(a, b, 2)) ++bad;
        }
        if (bad) std::printf("    window=%u format=%d P=%zu: %zu of %zu outputs differ\n", c.window, static_cast<int>(f), P, bad, t.size());
        NC_CHECK_EQ(bad, 0u);
        NC_CHECK_EQ(paged.tokens_seen(), t.size());
      }
    }
  }
}

NC_TEST(paged_fp32_cache_equals_full_recompute_bit_for_bit) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 2);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 300, &err));
  auto poolp = std::make_shared<PagePool>();
  PagePool& pool = *poolp;
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 16, 32, pool));
  PagedCache paged;
  NC_CHECK(e.make_paged_cache(paged, poolp, CacheFormat::Fp32, 16));
  const auto t = random_tokens(300, 6);
  std::vector<float> all(300 * 2);
  NC_CHECK(e.forward_all(Impl::Avx2, t.data(), t.size(), all.data()));
  for (size_t i = 0; i < t.size(); ++i) {
    float o[2];
    NC_CHECK(e.step(paged, t[i], o));
    NC_CHECK(bits_equal(o, &all[i * 2], 2));
  }
}

NC_TEST(page_memory_is_what_the_arithmetic_says) {
  const Weights w = make_model(Cfg{}, 1);  // d=32, 2 layers, window 128
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  size_t b = 0;
  // fp32: 2 layers x (keys + values) x 8 slots x 32 values x 4 bytes
  NC_CHECK(e.page_bytes(CacheFormat::Fp32, 8, &b));
  NC_CHECK_EQ(b, static_cast<size_t>(2 * 2 * 8 * 32 * 4));
  // int8, scale per head: 2 layers x (8 slots x 32 bytes x 2 + 4 scales x 8 slots x 4 bytes x 2)
  NC_CHECK(e.page_bytes(CacheFormat::Int8PerHead, 8, &b));
  NC_CHECK_EQ(b, static_cast<size_t>(2 * (2 * 8 * 32 + 2 * 4 * 8 * 4)));
  NC_CHECK(e.page_bytes(CacheFormat::Int8PerToken, 8, &b));
  NC_CHECK_EQ(b, static_cast<size_t>(2 * (2 * 8 * 32 + 2 * 1 * 8 * 4)));
  NC_CHECK(e.page_bytes(CacheFormat::Fp32, 64, &b));
  NC_CHECK_EQ(b, static_cast<size_t>(2 * 2 * 64 * 32 * 4));
  NC_CHECK(!e.page_bytes(CacheFormat::Fp32, 0, &b));
  NC_CHECK(!e.page_bytes(CacheFormat::Fp32, 12, &b));   // not a multiple of 8
  NC_CHECK(!e.page_bytes(CacheFormat::Fp32, 520, &b));  // too big
  // A full window of pages is exactly the flat cache: the page size causes no overhead when it divides the window.
  for (CacheFormat f : kFormats) {
    KvCache flat;
    NC_CHECK(e.make_cache(flat, f));
    NC_CHECK(e.page_bytes(f, 16, &b));
    NC_CHECK_EQ(b * (128 / 16), flat.bytes());
  }
}

NC_TEST(a_paged_cache_holds_only_the_pages_its_history_needs) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 9);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  for (size_t P : {8, 16, 32, 64}) {
    auto poolp = std::make_shared<PagePool>();
    PagePool& pool = *poolp;
    NC_CHECK(make_pool(e, CacheFormat::Fp32, P, 64, pool));
    PagedCache c;
    NC_CHECK(e.make_paged_cache(c, poolp, CacheFormat::Fp32, P));
    NC_CHECK_EQ(c.pages_held(), 0u);  // nothing is taken until the first trade
    NC_CHECK_EQ(c.bytes_held(), 0u);
    NC_CHECK_EQ(pool.in_use(), 0u);
    const size_t cap = ceil_div(128, P) * P;
    const auto t = random_tokens(400, 1);
    float o[2];
    for (size_t i = 0; i < t.size(); ++i) {
      NC_CHECK(e.step(c, t[i], o));
      const size_t n = i + 1;
      NC_CHECK_EQ(c.pages_held(), ceil_div(std::min(n, cap), P));
      NC_CHECK_EQ(c.bytes_held(), c.pages_held() * pool.page_bytes());
      NC_CHECK_EQ(pool.in_use(), c.pages_held());
    }
    NC_CHECK_EQ(c.pages_held(), cap / P);  // a full window never holds more than cap / P pages
  }
}

NC_TEST(paged_steps_allocate_nothing_even_when_taking_pages) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 1);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  for (CacheFormat f : kFormats) {
    auto poolp = std::make_shared<PagePool>();
    PagePool& pool = *poolp;
    NC_CHECK(make_pool(e, f, 8, 64, pool));
    PagedCache c;
    NC_CHECK(e.make_paged_cache(c, poolp, f, 8));
    const auto t = random_tokens(400, 2);
    float o[2];
    NC_CHECK(e.step(c, t[0], o));  // warm up scratch
    const size_t before = g_allocations.load();
    for (size_t i = 1; i < t.size(); ++i) NC_CHECK(e.step(c, t[i], o));
    NC_CHECK_EQ(g_allocations.load() - before, 0u);
    NC_CHECK_EQ(c.pages_held(), 16u);
  }
}

NC_TEST(running_out_of_pages_refuses_the_step_and_changes_nothing) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 4);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  auto poolp = std::make_shared<PagePool>();
  PagePool& pool = *poolp;
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 8, 3, pool));  // room for 24 trades in total
  PagedCache c, hog;
  KvCache ref;
  NC_CHECK(e.make_paged_cache(c, poolp, CacheFormat::Fp32, 8, MemoryPolicy::Greedy));
  NC_CHECK(e.make_paged_cache(hog, poolp, CacheFormat::Fp32, 8, MemoryPolicy::Greedy));
  NC_CHECK(e.make_cache(ref));
  const auto t = random_tokens(40, 5);
  float o[2], p[2];
  for (size_t i = 0; i < 20; ++i) {  // 3 pages: 20 trades fit
    NC_CHECK(e.step(c, t[i], o));
    NC_CHECK(e.step(ref, t[i], p));
  }
  NC_CHECK_EQ(c.pages_held(), 3u);
  // The hog now needs its first page: none left.
  o[0] = o[1] = 123.f;
  NC_CHECK(!e.step(hog, t[0], o));
  NC_CHECK(o[0] == 123.f && o[1] == 123.f);
  NC_CHECK_EQ(hog.tokens_seen(), 0u);
  NC_CHECK_EQ(hog.pages_held(), 0u);
  NC_CHECK_EQ(hog.refused_for_memory(), 1u);
  NC_CHECK_EQ(pool.failed_acquires(), 1u);
  // c itself still has room in its current page for 4 more trades, then needs a fourth page.
  for (size_t i = 20; i < 24; ++i) {
    NC_CHECK(e.step(c, t[i], o));
    NC_CHECK(e.step(ref, t[i], p));
    NC_CHECK(bits_equal(o, p, 2));
  }
  NC_CHECK(!e.step(c, t[24], o));
  NC_CHECK_EQ(c.tokens_seen(), 24u);
  NC_CHECK_EQ(c.refused_for_memory(), 1u);
  // Repeating the refused step still changes nothing. Then freeing memory lets the very same trade go through, and
  // the history is intact: the output equals the uncached stream.
  NC_CHECK(!e.step(c, t[24], o));
  NC_CHECK_EQ(c.tokens_seen(), 24u);
  NC_CHECK_EQ(c.refused_for_memory(), 2u);
  c.release();  // frees all 3 pages (and forgets the history)
  NC_CHECK_EQ(pool.in_use(), 0u);
  NC_CHECK(e.step(hog, t[0], o));  // the hog can now run
  NC_CHECK_EQ(hog.pages_held(), 1u);
}

NC_TEST(refused_step_keeps_the_history_intact) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{32, 2, 4, 64, 16}, 4);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  auto poolp = std::make_shared<PagePool>();
  PagePool& pool = *poolp;
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 8, 4, pool));
  PagedCache a, b;
  KvCache ref;
  NC_CHECK(e.make_paged_cache(a, poolp, CacheFormat::Fp32, 8));
  NC_CHECK(e.make_paged_cache(b, poolp, CacheFormat::Fp32, 8));
  NC_CHECK(e.make_cache(ref));
  const auto t = random_tokens(200, 3);
  float o[2], p[2];
  // b takes 2 of the 4 pages, a takes the other 2 (window 16 = 2 pages of 8).
  for (size_t i = 0; i < 16; ++i) {
    NC_CHECK(e.step(b, t[i], o));
    NC_CHECK(e.step(a, t[i], o));
    NC_CHECK(e.step(ref, t[i], p));
  }
  NC_CHECK_EQ(pool.free_pages(), 0u);
  // A full-window instrument never needs a new page again: the ring wraps inside the pages it holds.
  for (size_t i = 16; i < 200; ++i) {
    NC_CHECK(e.step(a, t[i], o));
    NC_CHECK(e.step(ref, t[i], p));
    NC_CHECK(bits_equal(o, p, 2));
  }
  NC_CHECK_EQ(a.refused_for_memory(), 0u);
}

NC_TEST(many_instruments_share_one_pool_without_disturbing_each_other) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 12);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  for (CacheFormat f : kFormats) {
    const size_t N = 24, P = 16;
    auto poolp = std::make_shared<PagePool>();
    PagePool& pool = *poolp;
    NC_CHECK(make_pool(e, f, P, N * 8, pool));  // enough for every instrument to fill its window
    std::vector<PagedCache> paged(N);
    std::vector<KvCache> flat(N);
    std::vector<std::vector<Token>> toks(N);
    std::vector<size_t> pos(N, 0);
    for (size_t k = 0; k < N; ++k) {
      NC_CHECK(e.make_paged_cache(paged[k], poolp, f, P));
      NC_CHECK(e.make_cache(flat[k], f));
      toks[k] = random_tokens(300, 100 + static_cast<unsigned>(k));
    }
    std::mt19937 rng(8);
    size_t bad = 0;
    for (int it = 0; it < 6000; ++it) {
      const size_t k = rng() % N;
      if (pos[k] >= toks[k].size()) continue;
      float a[2], b[2];
      NC_CHECK(e.step(paged[k], toks[k][pos[k]], a));
      NC_CHECK(e.step(flat[k], toks[k][pos[k]], b));
      ++pos[k];
      if (!bits_equal(a, b, 2)) ++bad;
      size_t sum = 0;
      for (const auto& c : paged) sum += c.pages_held();
      if (it % 97 == 0) NC_CHECK_EQ(sum, pool.in_use());  // every page is held by exactly one instrument
    }
    NC_CHECK_EQ(bad, 0u);
    paged.clear();  // destroying the caches gives the pages back
    NC_CHECK_EQ(pool.in_use(), 0u);
  }
}

NC_TEST(pages_given_back_and_reused_carry_no_old_data) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 15);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  for (CacheFormat f : kFormats) {
    auto poolp = std::make_shared<PagePool>();
    PagePool& pool = *poolp;
    NC_CHECK(make_pool(e, f, 8, 16, pool));  // exactly one window
    PagedCache a, b;
    NC_CHECK(e.make_paged_cache(a, poolp, f, 8));
    NC_CHECK(e.make_paged_cache(b, poolp, f, 8));
    float o[2];
    const auto first = random_tokens(300, 1);
    for (const Token& t : first) NC_CHECK(e.step(a, t, o));
    NC_CHECK_EQ(pool.free_pages(), 0u);
    a.release();  // all 16 pages dirty with old data go back
    NC_CHECK_EQ(pool.free_pages(), 16u);
    // b now gets those pages and must behave exactly like a fresh cache.
    KvCache fresh;
    NC_CHECK(e.make_cache(fresh, f));
    const auto second = random_tokens(300, 2);
    for (const Token& t : second) {
      float x[2];
      NC_CHECK(e.step(b, t, o));
      NC_CHECK(e.step(fresh, t, x));
      NC_CHECK(bits_equal(o, x, 2));
    }
    // And a released cache starts a new history on its own.
    NC_CHECK_EQ(a.tokens_seen(), 0u);
    NC_CHECK_EQ(a.pages_held(), 0u);
    // It can also be used again: it takes pages afresh (b gives its back first) and behaves like a new cache.
    b.release();
    NC_CHECK_EQ(pool.in_use(), 0u);
    KvCache fresh2;
    NC_CHECK(e.make_cache(fresh2, f));
    for (const Token& t : second) {
      float x[2];
      NC_CHECK(e.step(a, t, o));
      NC_CHECK(e.step(fresh2, t, x));
      NC_CHECK(bits_equal(o, x, 2));
    }
    NC_CHECK_EQ(a.pages_held(), 16u);  // it really took its pages from the pool again, not stale ones
    NC_CHECK_EQ(pool.in_use(), 16u);
  }
}

NC_TEST(paged_cache_is_refused_when_it_does_not_fit) {
  const Weights w = make_model(Cfg{}, 1);
  Engine e, other;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  NC_CHECK(other.init(w, 8, &err));
  auto good_p = std::make_shared<PagePool>(), wrong_p = std::make_shared<PagePool>(), empty_p = std::make_shared<PagePool>();
  PagePool &good = *good_p, &wrong_size = *wrong_p;
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 16, 8, good));
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 8, 8, wrong_size));
  PagedCache c;
  NC_CHECK(!e.make_paged_cache(c, empty_p, CacheFormat::Fp32, 16));      // pool never initialised
  NC_CHECK(!e.make_paged_cache(c, wrong_p, CacheFormat::Fp32, 16));  // pages for 8 slots, cache wants 16
  NC_CHECK(!e.make_paged_cache(c, good_p, CacheFormat::Int8PerHead, 16)); // pages made for fp32
  NC_CHECK(!e.make_paged_cache(c, good_p, CacheFormat::Fp32, 12));
  NC_CHECK(!c.valid());
  NC_CHECK(e.make_paged_cache(c, good_p, CacheFormat::Fp32, 16));
  NC_CHECK(c.valid());
  NC_CHECK_EQ(c.page_slots(), 16u);
  // a window needing more than 64 pages is refused
  const Weights wide = make_model(Cfg{32, 2, 4, 64, 600}, 1);
  Engine ew;
  NC_CHECK(ew.init(wide, 8, &err));
  auto wpp = std::make_shared<PagePool>();
  PagePool& wp = *wpp;
  NC_CHECK(make_pool(ew, CacheFormat::Fp32, 8, 8, wp));
  PagedCache cw;
  NC_CHECK(!ew.make_paged_cache(cw, wpp, CacheFormat::Fp32, 8));  // 75 pages
  NC_CHECK(make_pool(ew, CacheFormat::Fp32, 16, 8, wp));
  NC_CHECK(ew.make_paged_cache(cw, wpp, CacheFormat::Fp32, 16));  // 38 pages
  // a cache made by one engine does not run on another
  if (avx2_available()) {
    float o[2];
    const auto t = random_tokens(2, 1);
    NC_CHECK(!other.step(c, t[0], o));
    NC_CHECK(!e.step(c, Token{99, 0, 0, 0}, o));  // unknown token
    NC_CHECK_EQ(c.pages_held(), 0u);  // refused steps do not take a page
    NC_CHECK(!e.step(c, t[0], nullptr));
    NC_CHECK_EQ(c.pages_held(), 0u);
  }
}

NC_TEST(moving_and_destroying_a_paged_cache_returns_its_pages) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 1);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  auto poolp = std::make_shared<PagePool>();
  PagePool& pool = *poolp;
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 16, 40, pool));
  float o[2];
  const auto t = random_tokens(50, 1);
  {
    PagedCache a;
    NC_CHECK(e.make_paged_cache(a, poolp, CacheFormat::Fp32, 16));
    for (size_t i = 0; i < 50; ++i) NC_CHECK(e.step(a, t[i], o));
    NC_CHECK_EQ(pool.in_use(), 4u);
    PagedCache b = std::move(a);  // moving transfers the pages, nothing is freed or duplicated
    NC_CHECK_EQ(pool.in_use(), 4u);
    NC_CHECK(!a.valid());
    NC_CHECK_EQ(b.tokens_seen(), 50u);
    PagedCache c;
    NC_CHECK(e.make_paged_cache(c, poolp, CacheFormat::Fp32, 16));
    for (size_t i = 0; i < 20; ++i) NC_CHECK(e.step(c, t[i], o));
    NC_CHECK_EQ(pool.in_use(), 6u);
    c = std::move(b);  // c's own two pages go back, it takes over b's four
    NC_CHECK_EQ(pool.in_use(), 4u);
    NC_CHECK_EQ(c.tokens_seen(), 50u);
  }
  NC_CHECK_EQ(pool.in_use(), 0u);
  NC_CHECK_EQ(pool.free_pages(), 40u);
}

// ---- what a paged cache does when memory runs out ----

NC_TEST(every_policy_equals_the_flat_cache_when_memory_is_plentiful) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{32, 2, 4, 64, 40}, 3);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  const auto t = random_tokens(300, 2);
  for (MemoryPolicy pol : {MemoryPolicy::Greedy, MemoryPolicy::ResetOnRefusal, MemoryPolicy::ReserveWindow}) {
    auto poolp = std::make_shared<PagePool>();
    NC_CHECK(make_pool(e, CacheFormat::Fp32, 16, 40, *poolp));
    PagedCache c;
    KvCache flat;
    NC_CHECK(e.make_paged_cache(c, poolp, CacheFormat::Fp32, 16, pol));
    NC_CHECK(e.make_cache(flat));
    NC_CHECK(c.policy() == pol);
    for (const Token& tok : t) {
      float a[2], b[2];
      NC_CHECK(e.step(c, tok, a));
      NC_CHECK(e.step(flat, tok, b));
      NC_CHECK(bits_equal(a, b, 2));
    }
    NC_CHECK_EQ(c.refused_for_memory(), 0u);
    NC_CHECK_EQ(c.memory_resets(), 0u);
  }
}

NC_TEST(reset_on_refusal_never_answers_from_a_history_with_a_hole) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 6);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  auto poolp = std::make_shared<PagePool>();
  PagePool& pool = *poolp;
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 8, 3, pool));  // 24 trades in all
  PagedCache a, b;
  NC_CHECK(e.make_paged_cache(a, poolp, CacheFormat::Fp32, 8));  // default policy
  NC_CHECK(e.make_paged_cache(b, poolp, CacheFormat::Fp32, 8));
  NC_CHECK(a.policy() == MemoryPolicy::ResetOnRefusal);
  const auto t = random_tokens(120, 4);
  float o[2], x[2];
  for (size_t i = 0; i < 24; ++i) NC_CHECK(e.step(a, t[i], o));
  NC_CHECK_EQ(pool.free_pages(), 0u);
  // b holds nothing, so being refused costs it nothing and counts no reset.
  NC_CHECK(!e.step(b, t[0], o));
  NC_CHECK_EQ(b.memory_resets(), 0u);
  NC_CHECK_EQ(b.refused_for_memory(), 1u);
  // a needs a fourth page: refused, and it gives all three back and forgets its history.
  o[0] = o[1] = 123.f;
  NC_CHECK(!e.step(a, t[24], o));
  NC_CHECK(o[0] == 123.f && o[1] == 123.f);
  NC_CHECK_EQ(a.tokens_seen(), 0u);
  NC_CHECK_EQ(a.pages_held(), 0u);
  NC_CHECK_EQ(a.memory_resets(), 1u);
  NC_CHECK_EQ(pool.in_use(), 0u);
  // The freed memory lets b run; later a starts afresh and equals a brand new cache fed from the trade after the refusal.
  for (size_t i = 0; i < 10; ++i) NC_CHECK(e.step(b, t[i], o));
  b.release();
  KvCache fresh;
  NC_CHECK(e.make_cache(fresh));
  for (size_t i = 25; i < 25 + 20; ++i) {
    NC_CHECK(e.step(a, t[i], o));
    NC_CHECK(e.step(fresh, t[i], x));
    NC_CHECK(bits_equal(o, x, 2));
  }
}

NC_TEST(reserve_window_admits_whole_instruments_or_none) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 8);  // window 128, so 16-trade pages need 8 per instrument
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  auto poolp = std::make_shared<PagePool>();
  PagePool& pool = *poolp;
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 16, 16, pool));  // room for exactly two instruments
  PagedCache c[3];
  KvCache flat[3];
  for (int k = 0; k < 3; ++k) {
    NC_CHECK(e.make_paged_cache(c[k], poolp, CacheFormat::Fp32, 16, MemoryPolicy::ReserveWindow));
    NC_CHECK(e.make_cache(flat[k]));
  }
  const auto t = random_tokens(400, 5);
  float o[2], x[2];
  NC_CHECK(e.step(c[0], t[0], o));
  NC_CHECK_EQ(pool.reserved(), 7u);  // 8 promised, 1 taken
  NC_CHECK_EQ(pool.in_use(), 1u);
  NC_CHECK(e.step(c[1], t[0], o));
  NC_CHECK_EQ(pool.reserved(), 14u);
  NC_CHECK_EQ(pool.available(), 0u);
  // The third is refused outright and holds nothing: no page, no promise, no history.
  NC_CHECK(!e.step(c[2], t[0], o));
  NC_CHECK_EQ(c[2].pages_held(), 0u);
  NC_CHECK_EQ(c[2].tokens_seen(), 0u);
  NC_CHECK_EQ(c[2].refused_for_memory(), 1u);
  NC_CHECK_EQ(c[2].memory_resets(), 0u);
  NC_CHECK_EQ(pool.reserved(), 14u);
  // The two admitted instruments are never refused afterwards and stay exact.
  NC_CHECK(e.step(flat[0], t[0], x));
  NC_CHECK(e.step(flat[1], t[0], x));
  for (size_t i = 1; i < t.size(); ++i) {
    for (int k = 0; k < 2; ++k) {
      NC_CHECK(e.step(c[k], t[i], o));
      NC_CHECK(e.step(flat[k], t[i], x));
      NC_CHECK(bits_equal(o, x, 2));
    }
  }
  NC_CHECK_EQ(pool.reserved(), 0u);
  NC_CHECK_EQ(pool.in_use(), 16u);
  NC_CHECK_EQ(c[0].refused_for_memory() + c[1].refused_for_memory(), 0u);
  // When one is released, the waiting one is admitted, and its promise is returned if it is released unused.
  c[0].release();
  NC_CHECK_EQ(pool.in_use(), 8u);
  NC_CHECK(e.step(c[2], t[0], o));
  NC_CHECK_EQ(pool.reserved(), 7u);
  c[2].release();
  NC_CHECK_EQ(pool.reserved(), 0u);  // the unused part of the promise went back
  NC_CHECK_EQ(pool.in_use(), 8u);
  c[1].release();
  NC_CHECK_EQ(pool.in_use(), 0u);
}

NC_TEST(a_bad_token_or_a_too_small_pool_reserves_nothing) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 8);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  auto poolp = std::make_shared<PagePool>();
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 16, 7, *poolp));  // a window needs 8
  PagedCache c;
  NC_CHECK(e.make_paged_cache(c, poolp, CacheFormat::Fp32, 16, MemoryPolicy::ReserveWindow));
  float o[2];
  NC_CHECK(!e.step(c, Token{99, 0, 0, 0}, o));
  NC_CHECK_EQ(poolp->reserved(), 0u);
  NC_CHECK_EQ(c.refused_for_memory(), 0u);  // a bad token is not a memory refusal
  NC_CHECK(!e.step(c, random_tokens(1, 1)[0], o));  // can never be admitted: the pool is smaller than one window
  NC_CHECK_EQ(poolp->reserved(), 0u);
  NC_CHECK_EQ(c.refused_for_memory(), 1u);
}

NC_TEST(a_cache_keeps_its_pool_alive) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 2);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  auto poolp = std::make_shared<PagePool>();
  NC_CHECK(make_pool(e, CacheFormat::Fp32, 16, 8, *poolp));
  std::weak_ptr<PagePool> weak = poolp;
  PagedCache c;
  NC_CHECK(e.make_paged_cache(c, poolp, CacheFormat::Fp32, 16));
  poolp.reset();  // the owner lets go first
  NC_CHECK(!weak.expired());
  float o[2];
  const auto t = random_tokens(50, 1);
  for (const Token& tok : t) NC_CHECK(e.step(c, tok, o));
  NC_CHECK_EQ(c.pages_held(), 4u);
  c.release();  // would write to freed memory if the pool had been destroyed
  NC_CHECK_EQ(c.pages_held(), 0u);
  NC_CHECK(!weak.expired());
  c = PagedCache();  // the last holder goes: now the pool is freed
  NC_CHECK(weak.expired());
  NC_CHECK(!e.make_paged_cache(c, std::shared_ptr<PagePool>(), CacheFormat::Fp32, 16));  // no pool at all
}

// ---- a smaller cache budget (plain recency eviction) ----

NC_TEST(a_budget_cache_equals_a_model_with_that_smaller_window) {
  if (!avx2_available()) return;
  // Same weights, window 64 in the file. A cache with budget K must give exactly what a model whose window IS K gives.
  const Weights big = make_model(Cfg{32, 2, 4, 64, 64, 0.6}, 17);
  Engine e_big;
  std::string err;
  NC_CHECK(e_big.init(big, 8, &err));
  const auto t = random_tokens(400, 5);
  for (size_t K : {1, 5, 8, 13, 16, 33, 63, 64}) {
    Weights small = big;
    small.window = static_cast<uint32_t>(K);
    Engine e_small;
    NC_CHECK(e_small.init(small, 8, &err));
    for (CacheFormat f : kFormats) {
      KvCache budget, window;
      NC_CHECK(e_big.make_cache(budget, f, K));
      NC_CHECK(e_small.make_cache(window, f));
      size_t bad = 0;
      for (const Token& tok : t) {
        float a[2], b[2];
        NC_CHECK(e_big.step(budget, tok, a));
        NC_CHECK(e_small.step(window, tok, b));
        if (!bits_equal(a, b, 2)) ++bad;
      }
      if (bad) std::printf("    budget %zu format %d: %zu outputs differ\n", K, static_cast<int>(f), bad);
      NC_CHECK_EQ(bad, 0u);
      NC_CHECK_EQ(budget.bytes(), window.bytes());
    }
  }
}

NC_TEST(a_budget_changes_the_answer_and_the_memory) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{32, 2, 4, 64, 64, 0.6}, 3);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  KvCache full, half, over;
  NC_CHECK(e.make_cache(full));
  NC_CHECK(e.make_cache(half, CacheFormat::Fp32, 32));
  NC_CHECK(e.make_cache(over, CacheFormat::Fp32, 1000));  // larger than the window: the window wins
  NC_CHECK_EQ(full.bytes(), static_cast<size_t>(2 * 2 * 64 * 32 * 4));
  NC_CHECK_EQ(half.bytes(), static_cast<size_t>(2 * 2 * 32 * 32 * 4));
  NC_CHECK_EQ(over.bytes(), full.bytes());
  const auto t = random_tokens(200, 2);
  size_t differ = 0, same_over = 0;
  for (size_t i = 0; i < t.size(); ++i) {
    float a[2], b[2], c[2];
    NC_CHECK(e.step(full, t[i], a));
    NC_CHECK(e.step(half, t[i], b));
    NC_CHECK(e.step(over, t[i], c));
    if (i >= 40 && !bits_equal(a, b, 2)) ++differ;
    if (bits_equal(a, c, 2)) ++same_over;
  }
  NC_CHECK(differ > 100);            // once the budget bites the answers really differ
  NC_CHECK_EQ(same_over, t.size());  // a budget above the window changes nothing
}

NC_TEST(a_paged_budget_cache_equals_the_flat_budget_cache_and_holds_fewer_pages) {
  if (!avx2_available()) return;
  const Weights w = make_model(Cfg{}, 4);  // window 128
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  const auto t = random_tokens(500, 6);
  for (CacheFormat f : kFormats) {
    for (size_t P : {8, 16, 32}) {
      for (size_t K : {20, 48, 64}) {
        auto poolp = std::make_shared<PagePool>();
        NC_CHECK(make_pool(e, f, P, 64, *poolp));
        PagedCache paged;
        KvCache flat;
        NC_CHECK(e.make_paged_cache(paged, poolp, f, P, MemoryPolicy::ResetOnRefusal, K));
        NC_CHECK(e.make_cache(flat, f, K));
        size_t bad = 0;
        for (const Token& tok : t) {
          float a[2], b[2];
          NC_CHECK(e.step(paged, tok, a));
          NC_CHECK(e.step(flat, tok, b));
          if (!bits_equal(a, b, 2)) ++bad;
        }
        NC_CHECK_EQ(bad, 0u);
        NC_CHECK_EQ(paged.pages_held(), ceil_div(K, P));
      }
    }
  }
}

// ---- grouped-query attention: several query heads share one key/value head ----

namespace {
// An ordinary model (one key/value head per query head) whose key and value weights are the grouped model's, copied
// to every query head of the group. The two must give identical answers.
Weights expand_to_full(const Weights& g) {
  Weights f = g;
  const uint32_t d = g.d_model, heads = g.n_heads, hd = d / heads, kvh = kv_heads(g), per = heads / kvh;
  for (uint32_t l = 0; l < g.n_layers; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    const Tensor& w = g.tensors.at(p + "qkv.weight");
    const Tensor& b = g.tensors.at(p + "qkv.bias");
    Tensor nw, nb;
    nw.dims = {3 * d, d}, nb.dims = {3 * d};
    nw.data.assign(w.data.begin(), w.data.begin() + static_cast<size_t>(d) * d);  // queries
    nb.data.assign(b.data.begin(), b.data.begin() + d);
    for (uint32_t part = 0; part < 2; ++part)  // keys, then values
      for (uint32_t h = 0; h < heads; ++h) {
        const size_t src = d + part * kvh * hd + (h / per) * hd;
        nw.data.insert(nw.data.end(), w.data.begin() + src * d, w.data.begin() + (src + hd) * d);
        nb.data.insert(nb.data.end(), b.data.begin() + src, b.data.begin() + src + hd);
      }
    f.tensors[p + "qkv.weight"] = std::move(nw);
    f.tensors[p + "qkv.bias"] = std::move(nb);
  }
  return f;
}

const Cfg kGqaConfigs[] = {Cfg{32, 2, 4, 64, 128, 0.5, 2}, Cfg{32, 2, 4, 64, 128, 0.5, 1}, Cfg{32, 2, 4, 64, 10, 0.5, 2},
                           Cfg{64, 3, 8, 96, 20, 0.5, 2}, Cfg{64, 2, 8, 96, 129, 0.5, 4}, Cfg{16, 1, 2, 24, 5, 0.5, 1},
                           Cfg{32, 2, 4, 64, 128, 2.0, 2}};
}  // namespace

NC_TEST(kv_heads_are_read_from_the_shape_of_the_qkv_matrix) {
  NC_CHECK_EQ(kv_heads(make_model(Cfg{}, 1)), 4u);
  NC_CHECK_EQ(kv_heads(make_model(Cfg{32, 2, 4, 64, 128, 0.5, 2}, 1)), 2u);
  NC_CHECK_EQ(kv_heads(make_model(Cfg{32, 2, 4, 64, 128, 0.5, 1}, 1)), 1u);
  NC_CHECK_EQ(kv_heads(make_model(Cfg{64, 2, 8, 96, 20, 0.5, 2}, 1)), 2u);
  Weights w = make_model(Cfg{}, 1);
  w.tensors.erase("blocks.0.qkv.weight");
  NC_CHECK_EQ(kv_heads(w), 0u);
}

NC_TEST(a_grouped_model_equals_an_ordinary_model_with_copied_key_value_weights) {
  if (!avx2_available()) return;
  // Reference and vector code, whole sequences and the streaming cache, every storage format: nothing may differ by a bit.
  for (const Cfg& c : kGqaConfigs) {
    if (c.wstd > 1.5) continue;
    const Weights g = make_model(c, 31);
    const Weights f = expand_to_full(g);
    Engine eg, ef;
    std::string err;
    NC_CHECK(eg.init(g, 300, &err));
    NC_CHECK(ef.init(f, 300, &err));
    const auto t = random_tokens(300, 12);
    for (Impl impl : {Impl::Reference, Impl::Avx2}) {
      std::vector<float> a(300 * 2), b(300 * 2);
      NC_CHECK(eg.forward_all(impl, t.data(), t.size(), a.data()));
      NC_CHECK(ef.forward_all(impl, t.data(), t.size(), b.data()));
      NC_CHECK(bits_equal(a.data(), b.data(), a.size()));
    }
    for (CacheFormat fmt : kFormats) {
      KvCache cg, cf;
      NC_CHECK(eg.make_cache(cg, fmt));
      NC_CHECK(ef.make_cache(cf, fmt));
      size_t bad = 0;
      for (const Token& tok : t) {
        float x[2], y[2];
        NC_CHECK(eg.step(cg, tok, x));
        NC_CHECK(ef.step(cf, tok, y));
        if (!bits_equal(x, y, 2)) ++bad;
      }
      if (bad) std::printf("    kvh=%u heads=%u format=%d: %zu outputs differ\n", c.kvh, c.heads, static_cast<int>(fmt), bad);
      NC_CHECK_EQ(bad, 0u);
    }
  }
}

NC_TEST(a_grouped_model_is_not_the_same_as_one_with_the_groups_swapped) {
  // Guards the test above: if the head-to-group mapping were wrong, these two models would still have to differ.
  const Weights g = make_model(Cfg{32, 2, 4, 64, 128, 0.5, 2}, 31);
  Weights f = expand_to_full(g);
  Tensor& w = f.tensors.at("blocks.0.qkv.weight");
  const size_t d = 32, hd = 8;
  for (size_t i = 0; i < hd * d; ++i) std::swap(w.data[(d + 0 * hd) * d + i], w.data[(d + 3 * hd) * d + i]);  // keys of head 0 and head 3
  Engine eg, ef;
  std::string err;
  NC_CHECK(eg.init(g, 100, &err));
  NC_CHECK(ef.init(f, 100, &err));
  const auto t = random_tokens(100, 3);
  std::vector<float> a(200), b(200);
  NC_CHECK(eg.forward_all(Impl::Reference, t.data(), t.size(), a.data()));
  NC_CHECK(ef.forward_all(Impl::Reference, t.data(), t.size(), b.data()));
  NC_CHECK(!bits_equal(a.data(), b.data(), a.size()));
}

NC_TEST(grouped_avx2_matches_reference) {
  if (!avx2_available()) return;
  for (const Cfg& c : kGqaConfigs) {
    const Weights w = make_model(c, 11);
    Engine e;
    std::string err;
    NC_CHECK(e.init(w, 300, &err));
    for (size_t L : {1, 7, 8, 9, 17, 130, 300}) {
      const auto t = random_tokens(L, static_cast<unsigned>(L));
      std::vector<float> a(L * 2), b(L * 2);
      NC_CHECK(e.forward_all(Impl::Reference, t.data(), L, a.data()));
      NC_CHECK(e.forward_all(Impl::Avx2, t.data(), L, b.data()));
      for (size_t i = 0; i < L * 2; ++i) NC_CHECK(std::isfinite(b[i]) && close(b[i], a[i], c.wstd > 1.5 ? 5e-3 : 2e-4));
    }
  }
}

NC_TEST(a_grouped_cache_equals_full_recompute_bit_for_bit) {
  if (!avx2_available()) return;
  for (const Cfg& c : kGqaConfigs) {
    const size_t bad = stream_mismatches(c, 700, 3);
    if (bad) std::printf("    kvh=%u heads=%u window=%u: %zu of 700 outputs differ\n", c.kvh, c.heads, c.window, bad);
    NC_CHECK_EQ(bad, 0u);
  }
}

NC_TEST(grouped_int8_cache_matches_fake_quantised_reference) {
  if (!avx2_available()) return;
  for (CacheFormat fmt : kInt8Formats)
    for (const Cfg& c : kGqaConfigs) {
      if (c.wstd > 1.5) continue;
      const DiffStats st = int8_vs_reference(c, fmt, 500, 9);
      NC_CHECK(st.median < 2e-5);
      NC_CHECK(st.p90 < 2e-2);
    }
}

NC_TEST(grouped_paged_caches_equal_flat_caches_bit_for_bit) {
  if (!avx2_available()) return;
  for (const Cfg& c : kGqaConfigs) {
    if (c.wstd > 1.5) continue;
    const Weights w = make_model(c, 21);
    Engine e;
    std::string err;
    NC_CHECK(e.init(w, 16, &err));
    const auto t = random_tokens(400, 4);
    for (CacheFormat f : kFormats)
      for (size_t P : {8, 32}) {
        if (ceil_div(c.window, P) > 64) continue;
        auto poolp = std::make_shared<PagePool>();
        NC_CHECK(make_pool(e, f, P, 64, *poolp));
        KvCache flat;
        PagedCache paged;
        NC_CHECK(e.make_cache(flat, f));
        NC_CHECK(e.make_paged_cache(paged, poolp, f, P));
        size_t bad = 0;
        for (const Token& tok : t) {
          float a[2], b[2];
          NC_CHECK(e.step(flat, tok, a));
          NC_CHECK(e.step(paged, tok, b));
          if (!bits_equal(a, b, 2)) ++bad;
        }
        NC_CHECK_EQ(bad, 0u);
      }
  }
}

NC_TEST(a_grouped_budget_cache_equals_a_model_with_that_smaller_window) {
  if (!avx2_available()) return;
  const Weights big = make_model(Cfg{32, 2, 4, 64, 64, 0.6, 2}, 17);
  Engine e_big;
  std::string err;
  NC_CHECK(e_big.init(big, 8, &err));
  const auto t = random_tokens(300, 5);
  for (size_t K : {5, 16, 33}) {
    Weights small = big;
    small.window = static_cast<uint32_t>(K);
    Engine e_small;
    NC_CHECK(e_small.init(small, 8, &err));
    for (CacheFormat f : kFormats) {
      KvCache budget, window;
      NC_CHECK(e_big.make_cache(budget, f, K));
      NC_CHECK(e_small.make_cache(window, f));
      for (const Token& tok : t) {
        float a[2], b[2];
        NC_CHECK(e_big.step(budget, tok, a));
        NC_CHECK(e_small.step(window, tok, b));
        NC_CHECK(bits_equal(a, b, 2));
      }
    }
  }
}

NC_TEST(grouped_cache_memory_is_what_the_arithmetic_says) {
  std::string err;
  size_t fp32[3] = {}, i8h[3] = {};
  int idx = 0;
  for (uint32_t kvh : {4u, 2u, 1u}) {
    const Weights w = make_model(Cfg{32, 2, 4, 64, 128, 0.5, kvh}, 1);
    Engine e;
    NC_CHECK(e.init(w, 8, &err));
    KvCache a, b, c;
    NC_CHECK(e.make_cache(a, CacheFormat::Fp32));
    NC_CHECK(e.make_cache(b, CacheFormat::Int8PerHead));
    NC_CHECK(e.make_cache(c, CacheFormat::Int8PerToken));
    fp32[idx] = a.bytes(), i8h[idx] = b.bytes();
    const size_t kvd = kvh * 8;
    NC_CHECK_EQ(a.bytes(), 2u * 2u * 128u * kvd * 4u);                              // layers x (keys + values) x slots x width x 4
    NC_CHECK_EQ(b.bytes(), 2u * (2u * 128u * kvd + 2u * 128u * kvh * 4u));          // int8 values + one float scale per head per slot
    NC_CHECK_EQ(c.bytes(), 2u * (2u * 128u * kvd + 2u * 128u * 1u * 4u));           // one scale per token
    ++idx;
  }
  NC_CHECK_EQ(fp32[0], fp32[1] * 2);
  NC_CHECK_EQ(fp32[0], fp32[2] * 4);
  NC_CHECK_EQ(fp32[0], 65536u);
  NC_CHECK(i8h[1] < i8h[0] && i8h[2] < i8h[1]);
}

NC_TEST(paged_pages_shrink_with_the_key_value_width) {
  std::string err;
  size_t bytes[3] = {};
  int idx = 0;
  for (uint32_t kvh : {4u, 2u, 1u}) {
    const Weights w = make_model(Cfg{32, 2, 4, 64, 128, 0.5, kvh}, 1);
    Engine e;
    NC_CHECK(e.init(w, 8, &err));
    size_t pb = 0;
    NC_CHECK(e.page_bytes(CacheFormat::Fp32, 16, &pb));
    bytes[idx++] = pb;
    NC_CHECK_EQ(pb, 2u * 2u * 16u * (kvh * 8u) * 4u);
  }
  NC_CHECK_EQ(bytes[0], bytes[1] * 2);
  NC_CHECK_EQ(bytes[0], bytes[2] * 4);
}

NC_TEST(a_key_value_width_that_fits_no_head_count_is_refused) {
  Weights w = make_model(Cfg{32, 2, 4, 64, 128, 0.5, 2}, 1);
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 8, &err));
  Weights three = make_model(Cfg{32, 2, 4, 64, 128, 0.5, 3}, 1);  // 3 does not divide 4 heads
  NC_CHECK(!e.init(three, 8, &err));
  NC_CHECK(!err.empty());
  Weights odd = w;  // rows that are not d + 2 * k * head size
  for (uint32_t l = 0; l < 2; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    odd.tensors[p + "qkv.weight"].dims = {32 + 2 * 12, 32};
    odd.tensors[p + "qkv.weight"].data.resize(static_cast<size_t>(32 + 24) * 32);
    odd.tensors[p + "qkv.bias"].dims = {32 + 24};
    odd.tensors[p + "qkv.bias"].data.resize(32 + 24);
  }
  NC_CHECK(!e.init(odd, 8, &err));
}
