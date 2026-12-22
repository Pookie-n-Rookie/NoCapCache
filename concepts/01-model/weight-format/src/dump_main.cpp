// nc_weights_dump FILE [--rewrite OUT]
// Prints the header and a hash of every tensor, so another program can compare.
// With --rewrite, also writes the loaded weights back out with the C++ writer (for a round-trip check).
#include <cstdio>
#include <cstring>

#include "nc/weights.hpp"

int main(int argc, char** argv) {
  if (argc != 2 && !(argc == 4 && std::strcmp(argv[2], "--rewrite") == 0)) {
    std::fprintf(stderr, "usage: nc_weights_dump FILE [--rewrite OUT]\n");
    return 2;
  }
  nc::Weights w;
  std::string err;
  if (!nc::load_weights(argv[1], w, &err)) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  if (argc == 4 && !nc::write_weights(argv[3], w, &err)) {
    std::fprintf(stderr, "rewrite failed: %s\n", err.c_str());
    return 1;
  }
  const bool shapes = nc::check_shapes(w, &err);
  std::printf("version=%u type=%u d=%u layers=%u heads=%u ff=%u window=%u gru=%u vocab=%u,%u,%u,%u\n", w.version,
              w.model_type, w.d_model, w.n_layers, w.n_heads, w.d_ff, w.window, w.gru_hidden, w.vocab[0], w.vocab[1],
              w.vocab[2], w.vocab[3]);
  std::printf("targets=%zu edges=%zu,%zu,%zu\n", w.y_mean.size(), w.ret_edges.size(), w.size_edges.size(), w.dt_edges.size());
  std::printf("ymean0=%.17g ystd0=%.17g ret0=%.17g size0=%.17g dt0=%.17g\n", w.y_mean[0], w.y_std[0],
              w.ret_edges.empty() ? 0.0 : w.ret_edges[0], w.size_edges.empty() ? 0.0 : w.size_edges[0],
              w.dt_edges.empty() ? 0.0 : w.dt_edges[0]);
  std::printf("shapes=%s\n", shapes ? "ok" : err.c_str());
  for (const auto& kv : w.tensors) {
    std::printf("tensor %s dims=", kv.first.c_str());
    for (size_t i = 0; i < kv.second.dims.size(); ++i) std::printf("%s%u", i ? "x" : "", kv.second.dims[i]);
    std::printf(" fnv=%016llx\n", static_cast<unsigned long long>(nc::fnv1a64(kv.second.data.data(), kv.second.data.size() * 4)));
  }
  return shapes ? 0 : 1;
}
