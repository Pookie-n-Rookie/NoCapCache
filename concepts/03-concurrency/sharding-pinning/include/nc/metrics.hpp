// A metrics stream that never slows the hot path.
//
// Each worker, every `metrics_every` trades it has dealt with, drops one small fixed-size sample (counters and the
// latency percentiles of the window just finished) into its own single-producer single-consumer ring. If the ring is
// full the sample is thrown away and a counter is bumped: the worker never waits, never allocates and takes no lock.
// A separate thread (MetricsWriter) empties the rings and writes one JSON object per line, which the dashboard reads.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>

namespace nc {

// What one worker reports about the trades since its previous sample. All times are nanoseconds.
struct MetricSample {
  uint32_t worker = 0;
  uint32_t queue_depth = 0;   // trades waiting in the worker's queue (approximate)
  uint64_t t_ns = 0;          // worker's clock when the sample was taken
  uint64_t handled = 0;       // trades dealt with so far (processed + dropped by conflation)
  uint64_t processed = 0;     // answered so far
  uint64_t dropped = 0;       // skipped by conflation so far
  uint64_t window_trades = 0; // answered in this window
  uint64_t step_p50 = 0, step_p99 = 0, step_max = 0;  // time inside the engine, this window
  uint64_t e2e_p50 = 0, e2e_p99 = 0, e2e_max = 0;     // due time to answer, this window
  uint64_t lost = 0;          // samples of this worker thrown away so far because the ring was full
};

// One line of JSON, no trailing newline. `run` labels the experiment (empty: omitted).
inline std::string metric_json(const MetricSample& m, const std::string& run = std::string()) {
  char b[640];
  const int n = std::snprintf(b, sizeof b,
                              "{%s%s%s\"worker\":%u,\"t_ms\":%.3f,\"queue\":%u,\"handled\":%llu,\"processed\":%llu,\"dropped\":%llu,"
                              "\"window\":%llu,\"step_p50\":%llu,\"step_p99\":%llu,\"step_max\":%llu,"
                              "\"e2e_p50\":%llu,\"e2e_p99\":%llu,\"e2e_max\":%llu,\"lost\":%llu}",
                              run.empty() ? "" : "\"run\":\"", run.c_str(), run.empty() ? "" : "\",", m.worker,
                              static_cast<double>(m.t_ns) / 1e6, m.queue_depth, static_cast<unsigned long long>(m.handled),
                              static_cast<unsigned long long>(m.processed), static_cast<unsigned long long>(m.dropped),
                              static_cast<unsigned long long>(m.window_trades), static_cast<unsigned long long>(m.step_p50),
                              static_cast<unsigned long long>(m.step_p99), static_cast<unsigned long long>(m.step_max),
                              static_cast<unsigned long long>(m.e2e_p50), static_cast<unsigned long long>(m.e2e_p99),
                              static_cast<unsigned long long>(m.e2e_max), static_cast<unsigned long long>(m.lost));
  return std::string(b, n > 0 ? static_cast<size_t>(n) : 0);
}

// Empties every worker's ring from its own thread and appends JSON lines to a file. `Server` needs workers() and
// poll_metrics(worker, sample&).
template <class Server>
class MetricsWriter {
 public:
  MetricsWriter() = default;
  ~MetricsWriter() { stop(); }
  MetricsWriter(const MetricsWriter&) = delete;
  MetricsWriter& operator=(const MetricsWriter&) = delete;

  // Opens `path` (appending when `append`) and starts the thread. False if the file cannot be opened.
  bool start(Server& server, const std::string& path, const std::string& run = std::string(), bool append = false) {
    if (thread_.joinable()) return false;
    file_ = std::fopen(path.c_str(), append ? "ab" : "wb");
    if (!file_) return false;
    server_ = &server, run_ = run, stop_.store(false), lines_ = 0;
    thread_ = std::thread([this] {
      while (!stop_.load(std::memory_order_acquire)) {
        drain();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      drain();
    });
    return true;
  }

  // Writes what is left and closes the file. Call after the server has finished so nothing more arrives.
  void stop() {
    if (thread_.joinable()) {
      stop_.store(true, std::memory_order_release);
      thread_.join();
    }
    if (file_) std::fclose(file_), file_ = nullptr;
  }

  uint64_t lines() const { return lines_; }  // valid after stop()

 private:
  void drain() {
    MetricSample m;
    for (size_t w = 0; w < server_->workers(); ++w)
      while (server_->poll_metrics(w, m)) {
        const std::string s = metric_json(m, run_);
        std::fwrite(s.data(), 1, s.size(), file_);
        std::fputc('\n', file_);
        ++lines_;
      }
    std::fflush(file_);
  }

  Server* server_ = nullptr;
  std::FILE* file_ = nullptr;
  std::string run_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  uint64_t lines_ = 0;
};

}  // namespace nc
