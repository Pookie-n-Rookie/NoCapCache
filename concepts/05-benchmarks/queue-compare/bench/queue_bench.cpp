// The lock-free SPSC queue against ordinary locked queues, under steady load and under sudden rushes.
//
//   queue_bench [--reps 5] [--seconds 2] [--cap 4096] [--work-ns 0,3000] [--base-rate 50000] [--burst 2000]
//               [--period-ms 10] [--producer-cpu 2] [--consumer-cpu 4] [--csv FILE]
//
// Three queues with one producer thread and one consumer thread:
//   spsc      the lock-free queue, consumer polls
//   mutex     a ring behind a std::mutex, consumer polls
//   blocking  the same ring plus a condition variable, consumer sleeps when idle
// Test 1, throughput: the producer pushes as fast as it can, the consumer does no work.
// Test 2, bursts: items are due on a schedule: a steady base rate, and every period a burst of `burst` items all due at
//   the same instant. The consumer spends --work-ns per item (a busy wait that stands in for the model step).
//   Latency of an item runs from the instant it was due until the consumer has finished its work. If the queue is full
//   when an item is due, it is dropped and counted. Every case repeats --reps times.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "nc/bench.hpp"
#include "nc/clock.hpp"
#include "nc/histogram.hpp"
#include "nc/mutex_queue.hpp"
#include "nc/spsc_queue.hpp"

namespace {

struct Item {
  uint64_t t_ns, seq;
};

inline void relax() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

inline void spin_for(const nc::Clock& clk, uint64_t ns) {
  if (!ns) return;
  const uint64_t end = clk.now_ns() + ns;
  while (clk.now_ns() < end) relax();
}

template <class Q>
constexpr bool kBlocking = false;
template <class T>
constexpr bool kBlocking<nc::BlockingQueue<T>> = true;

// ------------------------------------------------------------------ test 1: throughput
template <class Q>
double throughput_mitems(size_t cap, uint64_t items, int cpu_p, int cpu_c) {
  Q q(cap);
  std::atomic<bool> ready{false};
  uint64_t sum = 0;
  std::thread consumer([&] {
    nc::pin_to_core(static_cast<unsigned>(cpu_c));
    ready.store(true);
    Item x;
    uint64_t got = 0;
    if constexpr (kBlocking<Q>) {
      while (q.pop_wait(x)) sum += x.seq, ++got;
    } else {
      while (got < items)
        if (q.try_pop(x)) sum += x.seq, ++got;
    }
  });
  nc::pin_to_core(static_cast<unsigned>(cpu_p));
  while (!ready.load()) {
  }
  const nc::Clock& clk = nc::Clock::global();
  const uint64_t t0 = clk.now_ns();
  for (uint64_t i = 0; i < items;)
    if (q.try_push({0, i})) ++i;
  if constexpr (kBlocking<Q>) q.close();
  consumer.join();
  const uint64_t t1 = clk.now_ns();
  if (sum != items * (items - 1) / 2) std::fprintf(stderr, "queue lost items!\n");
  return static_cast<double>(items) / (static_cast<double>(t1 - t0) / 1e3);
}

// ------------------------------------------------------------------ test 2: bursts
struct BurstResult {
  nc::Histogram lat;
  uint64_t offered = 0, dropped = 0;
  double seconds = 0;
};

template <class Q>
BurstResult bursts(size_t cap, const std::vector<uint64_t>& offsets, uint64_t work_ns, int cpu_p, int cpu_c) {
  Q q(cap);
  BurstResult r;
  std::atomic<bool> ready{false}, producer_done{false};
  const nc::Clock& clk = nc::Clock::global();
  std::thread consumer([&] {
    nc::pin_to_core(static_cast<unsigned>(cpu_c));
    ready.store(true);
    Item x;
    auto handle = [&] {
      spin_for(clk, work_ns);
      const uint64_t t = clk.now_ns();
      r.lat.record(t > x.t_ns ? t - x.t_ns : 0);
    };
    if constexpr (kBlocking<Q>) {
      while (q.pop_wait(x)) handle();
    } else {
      for (;;) {
        const bool done = producer_done.load(std::memory_order_acquire);
        if (q.try_pop(x)) handle();
        else if (done) break;
        else relax();
      }
    }
  });
  nc::pin_to_core(static_cast<unsigned>(cpu_p));
  while (!ready.load()) {
  }
  const uint64_t start = clk.now_ns() + 2000000;  // 2 ms to get going
  for (uint64_t i = 0; i < offsets.size(); ++i) {
    const uint64_t due = start + offsets[i];
    while (clk.now_ns() < due) relax();
    ++r.offered;
    if (!q.try_push({due, i})) ++r.dropped;
  }
  r.seconds = static_cast<double>(clk.now_ns() - start) / 1e9;
  producer_done.store(true, std::memory_order_release);
  if constexpr (kBlocking<Q>) q.close();
  consumer.join();
  return r;
}

std::vector<uint64_t> make_schedule(double seconds, double base_rate, uint64_t burst, double period_ms) {
  std::vector<uint64_t> v;
  const uint64_t total_ns = static_cast<uint64_t>(seconds * 1e9);
  const uint64_t gap = static_cast<uint64_t>(1e9 / base_rate), period = static_cast<uint64_t>(period_ms * 1e6);
  for (uint64_t t = 0; t < total_ns; t += gap) v.push_back(t);
  for (uint64_t t = period / 2; t < total_ns; t += period)
    for (uint64_t k = 0; k < burst; ++k) v.push_back(t);
  std::stable_sort(v.begin(), v.end());
  return v;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

std::vector<uint64_t> parse_list(const std::string& s) {
  std::vector<uint64_t> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ',')) v.push_back(std::strtoull(x.c_str(), nullptr, 10));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  size_t reps = 5, cap = 4096;
  double seconds = 2, base_rate = 50000, period_ms = 10;
  uint64_t burst = 2000;
  std::vector<uint64_t> work = {0, 3000};
  int cpu_p = 2, cpu_c = 4;
  std::string csv_path;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--reps" && i + 1 < argc) reps = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
    else if (a == "--cap" && i + 1 < argc) cap = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--work-ns" && i + 1 < argc) work = parse_list(argv[++i]);
    else if (a == "--base-rate" && i + 1 < argc) base_rate = std::atof(argv[++i]);
    else if (a == "--burst" && i + 1 < argc) burst = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--period-ms" && i + 1 < argc) period_ms = std::atof(argv[++i]);
    else if (a == "--producer-cpu" && i + 1 < argc) cpu_p = std::atoi(argv[++i]);
    else if (a == "--consumer-cpu" && i + 1 < argc) cpu_c = std::atoi(argv[++i]);
    else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
    else return std::fprintf(stderr, "unknown argument %s\n", a.c_str()), 2;
  }
  FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
  if (csv) std::fprintf(csv, "test,queue,work_ns,median_a,min_a,max_a,median_b,median_c,median_drop_pct,unit\n");
  std::printf("producer cpu %d, consumer cpu %d, queue capacity %zu, %zu repetitions, tsc: %s\n\n", cpu_p, cpu_c, cap, reps, nc::Clock::global().uses_tsc() ? "yes" : "no");

  std::printf("1. throughput, consumer does no work (million items per second; median, min to max)\n");
  const uint64_t items = 10000000;
  const char* names[3] = {"spsc", "mutex", "blocking"};
  for (int q = 0; q < 3; ++q) {
    std::vector<double> v;
    for (size_t r = 0; r < reps; ++r)
      v.push_back(q == 0   ? throughput_mitems<nc::SpscQueue<Item>>(cap, items, cpu_p, cpu_c)
                  : q == 1 ? throughput_mitems<nc::MutexQueue<Item>>(cap, items, cpu_p, cpu_c)
                           : throughput_mitems<nc::BlockingQueue<Item>>(cap, items, cpu_p, cpu_c));
    std::sort(v.begin(), v.end());
    std::printf("  %-9s %8.2f   (%.2f to %.2f)\n", names[q], v[v.size() / 2], v.front(), v.back());
    if (csv) std::fprintf(csv, "throughput,%s,0,%.4f,%.4f,%.4f,,,,million_items_per_s\n", names[q], v[v.size() / 2], v.front(), v.back());
  }

  const std::vector<uint64_t> sched = make_schedule(seconds, base_rate, burst, period_ms);
  std::printf("\n2. bursts: base %.0f items/s plus %llu items due at once every %.0f ms (%zu items per run, mean %.0f/s)\n", base_rate,
              static_cast<unsigned long long>(burst), period_ms, sched.size(), static_cast<double>(sched.size()) / seconds);
  for (uint64_t wns : work) {
    std::printf("\n  consumer work per item: %llu ns   (latency in microseconds, median of %zu runs; p99 also shown as min to max)\n", static_cast<unsigned long long>(wns), reps);
    std::printf("  %-9s %9s %9s %9s %9s %18s %8s\n", "queue", "p50", "p99", "p99.9", "max", "p99 min..max", "dropped");
    for (int q = 0; q < 3; ++q) {
      std::vector<double> p50, p99, p999, mx, drop;
      for (size_t r = 0; r < reps; ++r) {
        BurstResult res = q == 0   ? bursts<nc::SpscQueue<Item>>(cap, sched, wns, cpu_p, cpu_c)
                          : q == 1 ? bursts<nc::MutexQueue<Item>>(cap, sched, wns, cpu_p, cpu_c)
                                   : bursts<nc::BlockingQueue<Item>>(cap, sched, wns, cpu_p, cpu_c);
        p50.push_back(static_cast<double>(res.lat.percentile(50)) / 1e3);
        p99.push_back(static_cast<double>(res.lat.percentile(99)) / 1e3);
        p999.push_back(static_cast<double>(res.lat.percentile(99.9)) / 1e3);
        mx.push_back(static_cast<double>(res.lat.max()) / 1e3);
        drop.push_back(100.0 * static_cast<double>(res.dropped) / static_cast<double>(res.offered));
      }
      const double lo = *std::min_element(p99.begin(), p99.end()), hi = *std::max_element(p99.begin(), p99.end());
      std::printf("  %-9s %9.1f %9.1f %9.1f %9.1f %8.1f ..%8.1f %7.2f%%\n", names[q], median(p50), median(p99), median(p999), median(mx), lo, hi, median(drop));
      if (csv)
        std::fprintf(csv, "bursts,%s,%llu,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,us_p50_p99_p999\n", names[q], static_cast<unsigned long long>(wns), median(p99), lo, hi, median(p50),
                     median(p999), median(drop));
    }
  }
  if (csv) std::fclose(csv);
  return 0;
}
