// False sharing, measured before and after.
//
//   fs_bench [--cpus 2,4,6,8,10] [--reps 7] [--counter-ops N] [--queue-items N] [--csv FILE]
//
// A: T threads each add to their own counter. Packed: the counters are neighbours in one array (they share cache
//    lines). Padded: each counter has a 64-byte line to itself. Nothing is logically shared, so any slowdown is false sharing.
// B: one producer and one consumer pass items through the SPSC queue. Packed: both indices on one cache line, re-read on
//    every call. Padded: separate lines, private copies of the other side's index.
// Every case is repeated; the table gives median, min and max.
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
#include "nc/spsc_queue.hpp"

namespace {

struct PackedCounter {
  std::atomic<uint64_t> v{0};
};
struct alignas(64) PaddedCounter {
  std::atomic<uint64_t> v{0};
};

template <class C>
double counters_ns_per_op(size_t threads, uint64_t ops, const std::vector<int>& cpus) {
  std::vector<C> c(threads);
  std::atomic<size_t> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> th;
  for (size_t t = 0; t < threads; ++t)
    th.emplace_back([&, t] {
      nc::pin_to_core(static_cast<unsigned>(cpus[t % cpus.size()]));
      ready.fetch_add(1);
      while (!go.load(std::memory_order_acquire)) {
      }
      for (uint64_t i = 0; i < ops; ++i) c[t].v.store(c[t].v.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    });
  while (ready.load() < threads) {
  }
  const nc::Clock& clk = nc::Clock::global();
  const uint64_t t0 = clk.now_ns();
  go.store(true, std::memory_order_release);
  for (auto& x : th) x.join();
  const uint64_t t1 = clk.now_ns();
  for (size_t t = 0; t < threads; ++t)
    if (c[t].v.load() != ops) std::fprintf(stderr, "counter lost updates!\n");
  return static_cast<double>(t1 - t0) / static_cast<double>(ops);  // wall time per operation of one thread
}

template <class Q>
double queue_mitems_per_s(uint64_t items, int cpu_p, int cpu_c) {
  Q q(1024);
  std::atomic<bool> ready{false};
  uint64_t sum = 0;
  std::thread consumer([&] {
    nc::pin_to_core(static_cast<unsigned>(cpu_c));
    ready.store(true);
    uint64_t x, got = 0;
    while (got < items)
      if (q.try_pop(x)) sum += x, ++got;
  });
  nc::pin_to_core(static_cast<unsigned>(cpu_p));
  while (!ready.load()) {
  }
  const nc::Clock& clk = nc::Clock::global();
  const uint64_t t0 = clk.now_ns();
  for (uint64_t i = 0; i < items;)
    if (q.try_push(i)) ++i;
  consumer.join();
  const uint64_t t1 = clk.now_ns();
  if (sum != items * (items - 1) / 2) std::fprintf(stderr, "queue lost items!\n");
  return static_cast<double>(items) / (static_cast<double>(t1 - t0) / 1e3);  // items per microsecond = million per second
}

struct Stats {
  double med, lo, hi;
};
Stats summarize(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {v[v.size() / 2], v.front(), v.back()};
}

std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ',')) v.push_back(std::atoi(x.c_str()));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> cpus = {2, 4, 6, 8, 10};
  size_t reps = 7;
  uint64_t counter_ops = 100000000, queue_items = 20000000;
  std::string csv_path;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--cpus" && i + 1 < argc) cpus = parse_ints(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--counter-ops" && i + 1 < argc) counter_ops = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--queue-items" && i + 1 < argc) queue_items = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
    else return std::fprintf(stderr, "unknown argument %s\n", a.c_str()), 2;
  }
  if (cpus.size() < 2) return std::fprintf(stderr, "need at least two cpus\n"), 2;
  FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
  if (csv) std::fprintf(csv, "experiment,layout,threads,median,min,max,unit\n");
  std::printf("cpus:");
  for (int c : cpus) std::printf(" %d", c);
  std::printf("   reps: %zu   tsc: %s\n\n", reps, nc::Clock::global().uses_tsc() ? "yes" : "no");

  std::printf("A. independent counters: wall time per increment (ns, lower is better)\n");
  std::printf("%-8s %-8s %10s %10s %10s\n", "threads", "layout", "median", "min", "max");
  for (size_t T = 1; T <= std::min<size_t>(cpus.size(), 5); ++T) {
    for (int padded = 0; padded < 2; ++padded) {
      std::vector<double> v;
      for (size_t r = 0; r < reps; ++r) v.push_back(padded ? counters_ns_per_op<PaddedCounter>(T, counter_ops, cpus) : counters_ns_per_op<PackedCounter>(T, counter_ops, cpus));
      const Stats s = summarize(v);
      std::printf("%-8zu %-8s %10.3f %10.3f %10.3f\n", T, padded ? "padded" : "packed", s.med, s.lo, s.hi);
      if (csv) std::fprintf(csv, "counters,%s,%zu,%.4f,%.4f,%.4f,ns_per_increment\n", padded ? "padded" : "packed", T, s.med, s.lo, s.hi);
    }
  }
  std::printf("\nB. SPSC queue between two cores: million items per second (higher is better)\n");
  std::printf("%-8s %-8s %10s %10s %10s\n", "", "layout", "median", "min", "max");
  for (int padded = 0; padded < 2; ++padded) {
    std::vector<double> v;
    for (size_t r = 0; r < reps; ++r)
      v.push_back(padded ? queue_mitems_per_s<nc::SpscQueue<uint64_t, nc::QueueLayout::Padded>>(queue_items, cpus[0], cpus[1])
                         : queue_mitems_per_s<nc::SpscQueue<uint64_t, nc::QueueLayout::Packed>>(queue_items, cpus[0], cpus[1]));
    const Stats s = summarize(v);
    std::printf("%-8s %-8s %10.2f %10.2f %10.2f\n", "", padded ? "padded" : "packed", s.med, s.lo, s.hi);
    if (csv) std::fprintf(csv, "queue,%s,2,%.4f,%.4f,%.4f,million_items_per_s\n", padded ? "padded" : "packed", s.med, s.lo, s.hi);
  }
  if (csv) std::fclose(csv);
  return 0;
}
