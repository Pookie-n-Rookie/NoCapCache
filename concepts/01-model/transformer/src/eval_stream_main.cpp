// nc_eval_stream WEIGHTS TOKENS FORMAT OUT
// Streams every chunk of TOKENS through a fresh cache of the given format, one trade at a time, and writes the model
// outputs. FORMAT: fp32 | int8head | int8token. TOKENS: "NCTOKENS", u32 chunks, u32 length, u8 tokens[chunks][length][4].
// OUT: float32 outputs[chunks][length][targets] (standardised units).
#include <cstdio>
#include <cstring>
#include <vector>

#include "nc/bench.hpp"
#include "nc/engine.hpp"

int main(int argc, char** argv) {
  if (argc != 5) return std::fprintf(stderr, "usage: nc_eval_stream WEIGHTS TOKENS fp32|int8head|int8token OUT\n"), 2;
  nc::CacheFormat fmt;
  if (!std::strcmp(argv[3], "fp32")) fmt = nc::CacheFormat::Fp32;
  else if (!std::strcmp(argv[3], "int8head")) fmt = nc::CacheFormat::Int8PerHead;
  else if (!std::strcmp(argv[3], "int8token")) fmt = nc::CacheFormat::Int8PerToken;
  else return std::fprintf(stderr, "unknown format\n"), 2;
  nc::Weights w;
  std::string err;
  if (!nc::load_weights(argv[1], w, &err)) return std::fprintf(stderr, "weights: %s\n", err.c_str()), 1;
  FILE* f = std::fopen(argv[2], "rb");
  if (!f) return std::fprintf(stderr, "cannot open tokens\n"), 1;
  char magic[8];
  uint32_t n = 0, L = 0;
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "NCTOKENS", 8) != 0 || std::fread(&n, 4, 1, f) != 1 || std::fread(&L, 4, 1, f) != 1)
    return std::fprintf(stderr, "bad tokens header\n"), 1;
  std::vector<nc::Token> toks(static_cast<size_t>(n) * L);
  if (std::fread(toks.data(), 4, toks.size(), f) != toks.size()) return std::fprintf(stderr, "tokens truncated\n"), 1;
  std::fclose(f);
  nc::Engine e;
  if (!e.init(w, 8, &err)) return std::fprintf(stderr, "engine: %s\n", err.c_str()), 1;
  nc::KvCache cache;
  if (!e.make_cache(cache, fmt)) return std::fprintf(stderr, "cache\n"), 1;
  const size_t nt = e.n_targets();
  std::vector<float> out(static_cast<size_t>(n) * L * nt);
  const nc::Clock& clk = nc::Clock::global();
  const uint64_t t0 = clk.now_ns();
  for (uint32_t c = 0; c < n; ++c) {
    cache.reset();
    for (uint32_t i = 0; i < L; ++i)
      if (!e.step(cache, toks[static_cast<size_t>(c) * L + i], &out[(static_cast<size_t>(c) * L + i) * nt])) return std::fprintf(stderr, "step refused\n"), 1;
  }
  const uint64_t t1 = clk.now_ns();
  std::printf("%s: %zu steps in %.2f s (%.2f us per step), cache %zu bytes per instrument\n", argv[3], toks.size(),
              static_cast<double>(t1 - t0) / 1e9, static_cast<double>(t1 - t0) / 1e3 / static_cast<double>(toks.size()), cache.bytes());
  FILE* o = std::fopen(argv[4], "wb");
  if (!o || std::fwrite(out.data(), 4, out.size(), o) != out.size()) return std::fprintf(stderr, "write failed\n"), 1;
  std::fclose(o);
  return 0;
}
