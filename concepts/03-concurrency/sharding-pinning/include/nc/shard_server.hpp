// Sharded serving: every instrument belongs to exactly one worker thread, which owns its cache and an Engine of its
// own, so workers never share mutable model state and no locks are needed. One router thread (the caller of submit)
// hands each trade to its owner through a single-producer single-consumer queue.
//
//   router thread --submit()--> [SPSC queue 0] --> worker 0 (engine, caches of its instruments)
//                         \---> [SPSC queue 1] --> worker 1
//                          ...
// submit() must be called from one thread only. Results and statistics may be read after finish().
#pragma once
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "nc/bench.hpp"
#include "nc/conflate.hpp"
#include "nc/engine.hpp"
#include "nc/histogram.hpp"
#include "nc/metrics.hpp"
#include "nc/spsc_queue.hpp"

namespace nc {

struct TradeEvent {
  uint32_t instrument;
  Token tok;
  uint32_t seq;   // position in the input stream (only used to log what was processed)
  uint64_t t_ns;  // when the trade was due (or arrived); end-to-end latency is measured from here
};

enum class Assignment {
  Hash,        // a fixed hash of the instrument number: needs no knowledge of the load
  RoundRobin,  // instrument number modulo workers
  Balanced,    // heaviest instruments first, each to the least loaded worker, using ServerConfig::load_hint
};

// What a worker does when trades have piled up in its queue.
enum class Conflation {
  Off,     // process every trade in order
  Latest,  // take everything waiting (up to conflate_batch), process only the newest trade of each instrument
};

// One logged answer: which trade (TradeEvent::seq) and when its step finished.
struct Processed {
  uint32_t seq;
  uint64_t done_ns;
};

struct ServerConfig {
  size_t workers = 1;
  size_t instruments = 1;
  size_t queue_capacity = 4096;
  CacheFormat format = CacheFormat::Fp32;
  size_t budget = 0;                  // 0 = keep the whole window
  Assignment assignment = Assignment::Hash;
  std::vector<double> load_hint;      // expected trades per instrument (for Balanced); size == instruments
  std::vector<int> cpus;              // cpu for each worker; empty = do not pin
  bool measure = true;                // time every step (two clock reads)
  Conflation conflation = Conflation::Off;
  size_t conflate_batch = 1024;       // most trades taken off the queue at once when conflating
  size_t record_capacity = 0;         // > 0: log every processed trade (up to this many per worker) in WorkerStats::log
  size_t metrics_every = 0;           // > 0: each worker emits a MetricSample every this many trades (see metrics.hpp); needs measure
  size_t metrics_capacity = 1024;     // samples each worker's ring can hold; a full ring loses samples, never blocks
};

// Statistics owned by one worker thread. Aligned so two workers never write to the same cache line.
struct alignas(64) WorkerStats {
  uint64_t processed = 0;
  uint64_t refused = 0;  // steps the engine refused (never expected)
  uint64_t dropped = 0;  // trades skipped by conflation
  std::vector<Processed> log;  // only if ServerConfig::record_capacity > 0
  int cpu = -1;          // the cpu the worker was running on when it finished (-1 if unknown)
  Histogram step_ns;     // time inside Engine::step
  Histogram e2e_ns;      // from TradeEvent::t_ns to the step finishing: queueing plus the step
};

inline uint64_t shard_hash(uint64_t x) {  // splitmix64 finaliser
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// Which worker owns each instrument. Pure function of the configuration, so it is easy to test.
std::vector<uint32_t> assign_instruments(const ServerConfig& c);

template <QueueLayout L = QueueLayout::Padded>
class BasicShardServer {
 public:
  BasicShardServer() = default;
  ~BasicShardServer() { finish(); }
  BasicShardServer(const BasicShardServer&) = delete;
  BasicShardServer& operator=(const BasicShardServer&) = delete;

  // Builds everything and starts the workers; returns once every worker is ready (or one has failed).
  bool start(const Weights& w, const ServerConfig& cfg, std::string* err) {
    if (started_) return fail(err, "already started");
    if (cfg.workers == 0 || cfg.instruments == 0) return fail(err, "need at least one worker and one instrument");
    if (!cfg.cpus.empty() && cfg.cpus.size() < cfg.workers) return fail(err, "fewer cpus than workers");
    if (cfg.assignment == Assignment::Balanced && cfg.load_hint.size() != cfg.instruments) return fail(err, "load_hint must have one entry per instrument");
    cfg_ = cfg;
    owner_ = assign_instruments(cfg);
    slot_.assign(cfg.instruments, 0);
    std::vector<size_t> count(cfg.workers, 0);
    for (size_t i = 0; i < cfg.instruments; ++i) slot_[i] = static_cast<uint32_t>(count[owner_[i]]++);
    for (size_t k = 0; k < cfg.workers; ++k) {
      auto s = std::make_unique<Shard>(cfg.queue_capacity, cfg.metrics_capacity);
      s->n_local = count[k];
      shards_.push_back(std::move(s));
    }
    stats_.resize(cfg.workers);
    for (size_t k = 0; k < cfg.workers; ++k) shards_[k]->thread = std::thread([this, &w, k] { run_worker(w, k); });
    started_ = true;
    for (auto& s : shards_)
      while (s->state.load(std::memory_order_acquire) == 0) std::this_thread::yield();
    for (auto& s : shards_)
      if (s->state.load() == 2) {
        const std::string msg = s->error;
        finish();
        return fail(err, msg);
      }
    return true;
  }

  size_t owner_of(uint32_t instrument) const { return owner_[instrument]; }

  // Router thread only. False if the owner's queue is full (the trade is not queued).
  bool submit(const TradeEvent& ev) { return shards_[owner_[ev.instrument]]->q.try_push(ev); }

  // Stop accepting trades, let the workers finish everything queued, and join them.
  void finish() {
    if (!started_) return;
    for (auto& s : shards_) s->done.store(true, std::memory_order_release);
    for (auto& s : shards_)
      if (s->thread.joinable()) s->thread.join();
    started_ = false;
  }

  size_t workers() const { return cfg_.workers; }
  const WorkerStats& stats(size_t worker) const { return stats_[worker]; }
  size_t queue_depth(size_t worker) const { return shards_[worker]->q.size_approx(); }
  // Trades the worker has dealt with so far (processed or dropped); safe to read while the server runs.
  uint64_t handled(size_t worker) const { return shards_[worker]->handled.load(std::memory_order_acquire); }
  // Takes the oldest waiting metrics sample of a worker (any thread, but one at a time per worker). False if none.
  bool poll_metrics(size_t worker, MetricSample& m) { return shards_[worker]->metrics.try_pop(m); }
  // Samples a worker threw away because its ring was full.
  uint64_t metrics_lost(size_t worker) const { return shards_[worker]->lost.load(std::memory_order_acquire); }
  // The latest model output for an instrument (valid after finish()). False if it never got a trade.
  bool last_output(uint32_t instrument, float out[2]) const {
    const Shard& s = *shards_[owner_[instrument]];
    const uint32_t k = slot_[instrument];
    if (!s.seen[k]) return false;
    out[0] = s.last[2 * k];
    out[1] = s.last[2 * k + 1];
    return true;
  }
  size_t instruments_of(size_t worker) const { return shards_[worker]->n_local; }

 private:
  struct Shard {
    Shard(size_t cap, size_t mcap) : q(cap), metrics(mcap < 2 ? 2 : mcap) {}
    SpscQueue<TradeEvent, L> q;
    SpscQueue<MetricSample, L> metrics;  // worker -> writer
    alignas(64) std::atomic<uint64_t> lost{0};
    alignas(64) std::atomic<bool> done{false};
    std::atomic<int> state{0};  // 0 starting, 1 ready, 2 failed
    alignas(64) std::atomic<uint64_t> handled{0};
    std::string error;
    std::thread thread;
    size_t n_local = 0;
    std::vector<float> last;
    std::vector<uint8_t> seen;
  };

  static bool fail(std::string* err, const std::string& m) {
    if (err) *err = m;
    return false;
  }

  void run_worker(const Weights& w, size_t k) {
    Shard& s = *shards_[k];
    if (!cfg_.cpus.empty()) pin_to_core(static_cast<unsigned>(cfg_.cpus[k]));
    Engine eng;
    std::string err;
    std::vector<KvCache> caches(s.n_local);
    bool ok = eng.init(w, 512, &err);
    for (size_t i = 0; ok && i < s.n_local; ++i) ok = eng.make_cache(caches[i], cfg_.format, cfg_.budget);
    if (!ok) {
      s.error = err.empty() ? "could not build caches" : err;
      s.state.store(2, std::memory_order_release);
      return;
    }
    s.last.assign(2 * s.n_local, 0.f);
    s.seen.assign(s.n_local, 0);
    WorkerStats& st = stats_[k];
    const Clock& clk = Clock::global();
    s.state.store(1, std::memory_order_release);
    TradeEvent ev;
    float o[2];
    if (cfg_.record_capacity) st.log.reserve(cfg_.record_capacity);
    uint64_t handled = 0;
    // metrics: percentiles of the window since the previous sample; a full ring costs one counter bump, never a wait
    Histogram w_step, w_e2e;
    uint64_t w_trades = 0, lost = 0;
    const bool emit_metrics = cfg_.metrics_every > 0 && cfg_.measure;
    auto emit = [&] {
      MetricSample m;
      m.worker = static_cast<uint32_t>(k), m.queue_depth = static_cast<uint32_t>(s.q.size_approx()), m.t_ns = clk.now_ns();
      m.handled = handled, m.processed = st.processed, m.dropped = st.dropped, m.window_trades = w_trades;
      m.step_p50 = w_step.percentile(50), m.step_p99 = w_step.percentile(99), m.step_max = w_step.max();
      m.e2e_p50 = w_e2e.percentile(50), m.e2e_p99 = w_e2e.percentile(99), m.e2e_max = w_e2e.max();
      m.lost = lost;
      if (!s.metrics.try_push(m)) s.lost.store(++lost, std::memory_order_release);
      w_step.reset(), w_e2e.reset(), w_trades = 0;
    };
    auto note = [&] {
      s.handled.store(++handled, std::memory_order_release);
      if (emit_metrics && handled % cfg_.metrics_every == 0) emit();
    };
    auto process = [&](const TradeEvent& e) {
      const uint32_t i = slot_[e.instrument];
      const uint64_t t0 = cfg_.measure ? clk.now_ns() : 0;
      if (!eng.step(caches[i], e.tok, o)) {
        ++st.refused;
        return;
      }
      if (cfg_.measure || cfg_.record_capacity) {
        const uint64_t t1 = clk.now_ns();
        if (cfg_.measure) {
          st.step_ns.record(t1 - t0);
          st.e2e_ns.record(t1 > e.t_ns ? t1 - e.t_ns : 0);
          if (emit_metrics) w_step.record(t1 - t0), w_e2e.record(t1 > e.t_ns ? t1 - e.t_ns : 0), ++w_trades;
        }
        if (st.log.size() < cfg_.record_capacity) st.log.push_back({e.seq, t1});
      }
      s.last[2 * i] = o[0];
      s.last[2 * i + 1] = o[1];
      s.seen[i] = 1;
      ++st.processed;
    };
    if (cfg_.conflation == Conflation::Latest) {
      const size_t B = std::max<size_t>(1, cfg_.conflate_batch);
      std::vector<TradeEvent> batch(B);
      std::vector<uint8_t> keep(B);
      Conflator conf(cfg_.instruments);
      for (;;) {
        const bool finished = s.done.load(std::memory_order_acquire);  // read before the queue, see below
        size_t n = 0;
        while (n < B && s.q.try_pop(batch[n])) ++n;
        if (n == 0) {
          if (finished) break;
#if defined(__x86_64__) || defined(__i386__)
          __builtin_ia32_pause();
#endif
          continue;
        }
        conf.select(batch.data(), n, keep.data());
        for (size_t j = 0; j < n; ++j) {
          if (keep[j]) process(batch[j]);
          else ++st.dropped;
          note();
        }
      }
    } else {
      for (;;) {
        // Read the flag BEFORE looking at the queue. The router sets it only after its last push, so if it was already
        // set when we looked, an empty queue really is empty for good. (Reading it after a failed pop would leave a
        // window where a last trade lands between the two reads and is lost.)
        const bool finished = s.done.load(std::memory_order_acquire);
        if (s.q.try_pop(ev)) {
          process(ev);
          note();
        } else if (finished) {
          break;
        } else {
#if defined(__x86_64__) || defined(__i386__)
          __builtin_ia32_pause();
#endif
        }
      }
    }
    if (emit_metrics && handled % cfg_.metrics_every != 0) emit();  // the last, shorter window
#ifdef __linux__
    st.cpu = sched_getcpu();
#endif
  }

  ServerConfig cfg_;
  std::vector<uint32_t> owner_;
  std::vector<uint32_t> slot_;
  std::vector<std::unique_ptr<Shard>> shards_;
  std::vector<WorkerStats> stats_;
  bool started_ = false;
};

using ShardServer = BasicShardServer<QueueLayout::Padded>;

}  // namespace nc
