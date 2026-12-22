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

  // Standardised output -> real units (log1p of mean |return in bps|, log1p of mean gap in ms).
  void to_real(const float* standardised, double* real) const;

 private:
  struct State;
  std::unique_ptr<State> s_;
};

}  // namespace nc
