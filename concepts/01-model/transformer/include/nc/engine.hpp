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

#include "nc/page_pool.hpp"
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

// What a paged cache does when the pool has no page for its next trade.
//   Greedy          refuse the trade and keep what it has. The trade is missing from its history, so later answers come
//                   from a history with a hole in it. Only for comparison; never use it for real answers.
//   ResetOnRefusal  refuse the trade, give every page back and forget the history, so the instrument starts a clean
//                   history on its next trade. Answers are never based on a history with a hole, and the freed pages
//                   let others finish. (Default.)
//   ReserveWindow   on its first trade, promise itself all the pages a full window can need, or be refused outright and
//                   hold nothing. Once admitted it can never be refused for memory. Pages are still only taken as the
//                   history grows, but the promised ones are kept for it.
enum class MemoryPolicy { Greedy, ResetOnRefusal, ReserveWindow };

// The same keys and values as a KvCache, but kept in fixed-size pages taken from a shared PagePool as the history
// grows, instead of one block sized for the full window. A page holds `page_slots` trades for every layer.
// An instrument with 20 trades of history holds ceil(20 / page_slots) pages, not a full window. Output is bit-for-bit
// the same as KvCache with the same format. The cache keeps the pool alive, so a pool can never be freed under it;
// destroying or releasing the cache gives its pages back. A PagedCache, like a KvCache, belongs to one instrument and one thread.
class PagedCache {
 public:
  PagedCache();
  ~PagedCache();
  PagedCache(PagedCache&&) noexcept;
  PagedCache& operator=(PagedCache&&) noexcept;
  PagedCache(const PagedCache&) = delete;
  PagedCache& operator=(const PagedCache&) = delete;

  bool valid() const { return d_ != nullptr; }
  size_t tokens_seen() const;
  size_t pages_held() const;
  size_t bytes_held() const;      // pages_held * page size
  size_t page_slots() const;
  size_t refused_for_memory() const;  // steps refused because the pool had no page for them
  size_t memory_resets() const;       // times the history was thrown away because of such a refusal
  MemoryPolicy policy() const;
  CacheFormat format() const;
  void release();  // give every page back and forget the history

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
  // `budget` > 0 keeps only the latest min(budget, window) trades: a smaller cache that attends to fewer trades (plain
  // recency eviction). Its output equals a model run with that smaller window; 0 means the model's own window.
  bool make_cache(KvCache& cache, CacheFormat fmt = CacheFormat::Fp32, size_t budget = 0) const;

  // Feeds ONE new token and writes the model output for it (n_targets floats, standardised). The result is
  // bit-for-bit what forward_all would give for this position if it were run over the instrument's whole
  // history, but the work is one token, not the whole window. AVX2 only. Returns false, changing nothing
  // (the cache is not advanced), for an unknown token value, an unmade cache, or a CPU without AVX2.
  bool step(KvCache& cache, const Token& tok, float* out);

  // Bytes one page must have for this model, format and page size (page_slots: a multiple of 8, at most 512).
  bool page_bytes(CacheFormat fmt, size_t page_slots, size_t* bytes) const;
  // Makes an empty paged cache that draws from `pool`; pool.page_bytes() must equal page_bytes(). No page is taken
  // until the first step. Refuses (returns false) a mismatched or uninitialised pool, or a page size that would need
  // more than 64 pages per window.
  bool make_paged_cache(PagedCache& cache, const std::shared_ptr<PagePool>& pool, CacheFormat fmt, size_t page_slots,
                        MemoryPolicy policy = MemoryPolicy::ResetOnRefusal, size_t budget = 0) const;
  // As step() above. Also returns false when the next trade needs a page the pool cannot give; what happens to the
  // cache then depends on its MemoryPolicy.
  bool step(PagedCache& cache, const Token& tok, float* out);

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
