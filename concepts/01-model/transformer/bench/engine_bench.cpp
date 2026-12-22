// Per-call latency of one prediction, no cache: every call recomputes the whole context.
// Usage: engine_bench [WEIGHTS.ncw]   (without a file, a random model of the default shape is used: the cost does not depend on the values)
#include <cstdio>
#include <cstdlib>
#include <random>

#include "nc/bench.hpp"
#include "nc/engine.hpp"

namespace {
nc::Weights random_default() {
  std::mt19937 rng(1);
  std::normal_distribution<float> g(0.f, 0.3f);
  nc::Weights w;
  w.model_type = nc::kTransformer;
  w.d_model = 32, w.n_layers = 2, w.n_heads = 4, w.d_ff = 64, w.window = 128;
  w.vocab[0] = 17, w.vocab[1] = 16, w.vocab[2] = 12, w.vocab[3] = 2;
  w.y_mean = {0, 0};
  w.y_std = {1, 1};
  auto add = [&](const std::string& n, std::vector<uint32_t> dims) {
    nc::Tensor t;
    t.dims = dims;
    t.data.resize(t.numel());
    for (auto& x : t.data) x = g(rng);
    w.tensors[n] = std::move(t);
  };
  const uint32_t d = 32, ff = 64;
  add("embed.emb_price.weight", {17, d}), add("embed.emb_size.weight", {16, d}), add("embed.emb_dt.weight", {12, d}), add("embed.emb_side.weight", {2, d});
  for (int i = 0; i < 2; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    add(p + "ln1.weight", {d}), add(p + "ln1.bias", {d}), add(p + "qkv.weight", {3 * d, d}), add(p + "qkv.bias", {3 * d});
    add(p + "proj.weight", {d, d}), add(p + "proj.bias", {d}), add(p + "ln2.weight", {d}), add(p + "ln2.bias", {d});
    add(p + "fc1.weight", {ff, d}), add(p + "fc1.bias", {ff}), add(p + "fc2.weight", {d, ff}), add(p + "fc2.bias", {d});
  }
  add("ln_f.weight", {d}), add("ln_f.bias", {d}), add("head.weight", {2, d}), add("head.bias", {2});
  return w;
}
}  // namespace

int main(int argc, char** argv) {
  nc::Weights w;
  std::string err;
  if (argc > 1) {
    if (!nc::load_weights(argv[1], w, &err)) return std::fprintf(stderr, "weights: %s\n", err.c_str()), 1;
  } else {
    w = random_default();
  }
  nc::Engine e;
  if (!e.init(w, 512, &err)) return std::fprintf(stderr, "engine: %s\n", err.c_str()), 1;
  const nc::Clock& clk = nc::Clock::global();
  std::printf("pinned: %s   tsc: %s   avx2: %s   window=%zu\n", nc::pin_to_core(2) ? "core 2" : "no", clk.uses_tsc() ? "yes" : "no",
              nc::avx2_available() ? "yes" : "no", e.window());
  std::mt19937 rng(7);
  std::vector<nc::Token> t(512);
  for (auto& x : t) x = {static_cast<uint8_t>(rng() % 17), static_cast<uint8_t>(rng() % 16), static_cast<uint8_t>(rng() % 12), static_cast<uint8_t>(rng() % 2)};
  float out[1024];
  volatile float sink = 0;
  for (size_t L : {32, 128, 256}) {
    for (nc::Impl impl : {nc::Impl::Reference, nc::Impl::Avx2}) {
      if (impl == nc::Impl::Avx2 && !nc::avx2_available()) continue;
      const unsigned iters = impl == nc::Impl::Reference ? 300 : 3000;
      auto h = nc::run_closed_loop(clk, 50, iters, [&] {
        e.predict_last(impl, t.data(), L, out);
        sink = sink + out[0];
      });
      nc::print_summary(std::string(impl == nc::Impl::Reference ? "reference  " : "avx2       ") + " predict_last L=" + std::to_string(L), h);
    }
    if (nc::avx2_available()) {
      auto h = nc::run_closed_loop(clk, 50, 3000, [&] {
        e.forward_all(nc::Impl::Avx2, t.data(), L, out);
        sink = sink + out[0];
      });
      nc::print_summary("avx2        forward_all  L=" + std::to_string(L), h);
    }
  }
  // Streaming with a cache: one token per call, window full.
  if (nc::avx2_available()) {
    for (nc::CacheFormat fmt : {nc::CacheFormat::Fp32, nc::CacheFormat::Int8PerHead, nc::CacheFormat::Int8PerToken}) {
      nc::KvCache cache;
      e.make_cache(cache, fmt);
      float o[2];
      for (size_t i = 0; i < 400; ++i) e.step(cache, t[i], o);  // fill the window and wrap the ring
      size_t k = 0;
      auto h = nc::run_closed_loop(clk, 200, 200000, [&] {
        e.step(cache, t[k], o);
        k = (k + 1) & 511;
        sink = sink + o[0];
      });
      const char* name = fmt == nc::CacheFormat::Fp32 ? "fp32 " : (fmt == nc::CacheFormat::Int8PerHead ? "int8 per head " : "int8 per trade");
      nc::print_summary(std::string("avx2 step, cache ") + name, h);
      std::printf("    cache memory per instrument: %zu bytes\n", cache.bytes());
    }
  }
  (void)sink;
  return 0;
}
