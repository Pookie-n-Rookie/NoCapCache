// nc_parity WEIGHTS FIXTURE [--tol T]
// Compares the C++ engine with outputs recorded from the PyTorch model.
// Fixture: "NCPARITY", u32 chunks, u32 length, then tokens u8[chunks][length][4], then float32 expected[chunks][length][targets].
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "nc/engine.hpp"

namespace {
struct Diff {
  double max_abs = 0;
  size_t at = 0;
  void add(double a, double b, size_t i) {
    const double e = std::fabs(a - b);
    if (!(e <= max_abs)) max_abs = std::isnan(e) ? INFINITY : e, at = i;
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: nc_parity WEIGHTS FIXTURE [--tol T]\n");
    return 2;
  }
  double tol = 1e-4;
  if (argc == 5 && std::strcmp(argv[3], "--tol") == 0) tol = std::atof(argv[4]);
  nc::Weights w;
  std::string err;
  if (!nc::load_weights(argv[1], w, &err)) return std::fprintf(stderr, "weights: %s\n", err.c_str()), 1;
  FILE* f = std::fopen(argv[2], "rb");
  if (!f) return std::fprintf(stderr, "cannot open fixture\n"), 1;
  char magic[8];
  uint32_t n = 0, L = 0;
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "NCPARITY", 8) != 0 || std::fread(&n, 4, 1, f) != 1 || std::fread(&L, 4, 1, f) != 1)
    return std::fprintf(stderr, "bad fixture header\n"), 1;
  nc::Engine eng;
  if (!eng.init(w, L, &err)) return std::fprintf(stderr, "engine: %s\n", err.c_str()), 1;
  const size_t nt = eng.n_targets();
  std::vector<nc::Token> toks(static_cast<size_t>(n) * L);
  std::vector<float> expect(static_cast<size_t>(n) * L * nt);
  if (std::fread(toks.data(), 4, toks.size(), f) != toks.size() || std::fread(expect.data(), 4, expect.size(), f) != expect.size())
    return std::fprintf(stderr, "fixture truncated\n"), 1;
  std::fclose(f);

  Diff ref_py, avx_py, avx_ref, last_exact, stream_all, stream_py;
  double trunc_sum = 0, trunc_max = 0;
  size_t trunc_n = 0;
  std::vector<float> ref(L * nt), avx(L * nt), last(nt);
  const bool have_avx = nc::avx2_available();
  for (uint32_t c = 0; c < n; ++c) {
    const nc::Token* t = &toks[static_cast<size_t>(c) * L];
    const float* e = &expect[static_cast<size_t>(c) * L * nt];
    if (!eng.forward_all(nc::Impl::Reference, t, L, ref.data())) return std::fprintf(stderr, "reference refused input\n"), 1;
    for (size_t i = 0; i < L * nt; ++i) ref_py.add(ref[i], e[i], c * L * nt + i);
    if (have_avx) {
      if (!eng.forward_all(nc::Impl::Avx2, t, L, avx.data())) return std::fprintf(stderr, "avx2 refused input\n"), 1;
      for (size_t i = 0; i < L * nt; ++i) avx_py.add(avx[i], e[i], c * L * nt + i), avx_ref.add(avx[i], ref[i], c * L * nt + i);
      eng.predict_last(nc::Impl::Avx2, t, L, last.data());
      for (size_t k = 0; k < nt; ++k) last_exact.add(last[k], avx[(L - 1) * nt + k], k);
      // streaming with a cache: every output must equal the full recompute over the whole history, bit for bit
      nc::KvCache cache;
      eng.make_cache(cache);
      std::vector<float> one(nt);
      const size_t win = eng.window();
      for (uint32_t i = 0; i < L; ++i) {
        if (!eng.step(cache, t[i], one.data())) return std::fprintf(stderr, "step refused input\n"), 1;
        for (size_t k = 0; k < nt; ++k) {
          stream_all.add(one[k], avx[i * nt + k], i);
          stream_py.add(one[k], e[i * nt + k], i);
        }
        // What a server without a cache would answer: recompute over only the last `window` trades.
        if (i + 1 >= win && win <= L) {
          eng.predict_last(nc::Impl::Avx2, t + (i + 1 - win), win, last.data());
          for (size_t k = 0; k < nt; ++k) {
            const double dd = std::fabs(static_cast<double>(last[k]) - one[k]);
            trunc_sum += dd, ++trunc_n, trunc_max = std::max(trunc_max, dd);
          }
        }
      }
    }
  }
  std::printf("chunks=%u length=%u targets=%zu tolerance=%g (standardised units)\n", n, L, nt, tol);
  std::printf("max |reference(double) - python|  = %.3e\n", ref_py.max_abs);
  bool ok = ref_py.max_abs <= tol;
  if (have_avx) {
    std::printf("max |avx2(float)      - python|  = %.3e\n", avx_py.max_abs);
    std::printf("max |avx2(float)      - reference| = %.3e\n", avx_ref.max_abs);
    std::printf("max |predict_last - forward_all last row| = %.3e (must be 0)\n", last_exact.max_abs);
    std::printf("streaming with cache: max |step - forward_all over the whole history| = %.3e (must be 0)\n", stream_all.max_abs);
    std::printf("streaming with cache: max |step - python|                           = %.3e\n", stream_py.max_abs);
    if (trunc_n)
      std::printf("recompute of only the last %zu trades vs the cached stream: mean |diff| = %.3e, max = %.3e (standardised units, %zu values)\n",
                  eng.window(), trunc_sum / static_cast<double>(trunc_n), trunc_max, trunc_n);
    ok = ok && avx_py.max_abs <= tol && avx_ref.max_abs <= tol && last_exact.max_abs == 0 && stream_all.max_abs == 0 && stream_py.max_abs <= tol;
  } else {
    std::printf("avx2 not available on this CPU: only the reference was checked\n");
  }
  std::printf("%s\n", ok ? "PARITY OK" : "PARITY FAILED");
  return ok ? 0 : 1;
}
