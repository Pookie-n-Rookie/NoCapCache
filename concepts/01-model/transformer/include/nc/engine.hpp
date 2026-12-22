// Single-instrument inference engine for the tiny transformer. No cache: every call recomputes the whole context.
//
// Two implementations of the same model:
//   Reference  plain loops in double precision with std::exp and std::tanh. Slow and easy to read.
//   Avx2       float, 8 lanes, fused multiply-add, vectorised exp. This is the fast path.
// An Engine object owns its scratch memory and is NOT safe to call from two threads at once;
// give each worker its own Engine (the weights are small).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "nc/weights.hpp"

namespace nc {

struct Token {
  uint8_t price, size, dt, side;  // bucket numbers, see training-python/nc_model/tokens.py
};

enum class Impl { Reference, Avx2 };

// True if this CPU can run the Avx2 implementation.
bool avx2_available();

// How cached keys and values are stored.
//   Fp32          32-bit floats, exact.
//   Int8PerHead   8-bit integers, one float scale per (trade, head, keys or values): 8 values share a scale.
//   Int8PerToken  8-bit integers, one float scale per (trade, keys or values): all 32 values share a scale.
enum class CacheFormat { Fp32, Int8PerHead, Int8PerToken };

// Keys and values of the last `window` tokens of ONE instrument, for every layer. Create with Engine::make_cache.
// Memory is allocated once, when the cache is made; stepping never allocates.
class KvCache {
 public:
  KvCache();
  ~KvCache();
  KvCache(KvCache&&) noexcept;
  KvCache& operator=(KvCache&&) noexcept;
  KvCache(const KvCache&) = delete;
  KvCache& operator=(const KvCache&) = delete;

  bool valid() const { return d_ != nullptr; }
  size_t tokens_seen() const;  // how many tokens have been fed in since creation or reset
  size_t bytes() const;        // memory held by the cached keys and values (and their scales)
  CacheFormat format() const;
  void reset();               // forget everything (the memory is kept)

 private:
  friend class Engine;
  struct Data;
  std::unique_ptr<Data> d_;
};

class Engine {
 public:
  Engine();
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Copies what it needs from `w` (a transformer file that passed check_shapes). `max_len` is the longest
  // context it will ever be asked to run. Returns false and fills `err` if the model cannot be served.
  bool init(const Weights& w, size_t max_len, std::string* err);

  size_t max_len() const;
  size_t n_targets() const;
  size_t window() const;

  // Model output at every position of the context: out has L * n_targets floats (standardised units).
  // Position i sees only the last `window` tokens up to and including i, exactly as in training.
  // Returns false (and writes nothing) for an empty context, a context longer than max_len, an unknown
  // token value, or an unavailable implementation.
  bool forward_all(Impl impl, const Token* toks, size_t L, float* out);

  // Output at the final position only: n_targets floats. The last layer skips work for earlier positions,
  // so this is faster than forward_all but gives bit-identical numbers for that position.
  bool predict_last(Impl impl, const Token* toks, size_t L, float* out);

  // Streaming mode. Makes an empty cache sized for this model (window rounded up to a multiple of 8).
  bool make_cache(KvCache& cache, CacheFormat fmt = CacheFormat::Fp32) const;

  // Feeds ONE new token and writes the model output for it (n_targets floats, standardised). The result is
  // bit-for-bit what forward_all would give for this position if it were run over the instrument's whole
  // history, but the work is one token, not the whole window. AVX2 only. Returns false, changing nothing
  // (the cache is not advanced), for an unknown token value, an unmade cache, or a CPU without AVX2.
  bool step(KvCache& cache, const Token& tok, float* out);

  // Test and measurement aid, not a serving path: the double-precision reference with every key and value passed
  // through the same quantise/dequantise as the int8 cache. The int8 cache must agree with this to float rounding.
  bool forward_fake_quant(CacheFormat fmt, const Token* toks, size_t L, float* out);

  // Standardised output -> real units (log1p of mean |return in bps|, log1p of mean gap in ms).
  void to_real(const float* standardised, double* real) const;

 private:
  struct State;
  std::unique_ptr<State> s_;
};

}  // namespace nc
