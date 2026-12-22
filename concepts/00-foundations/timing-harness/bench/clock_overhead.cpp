// Reports the clock's own cost, how well the cycle counter tracks the OS clock, and the cost of record().
#include <cstdio>

#include "nc/bench.hpp"

int main() {
  const nc::Clock clk(500);
  std::printf("cycle counter in use : %s (invariant TSC reported: %s)\n", clk.uses_tsc() ? "yes" : "no, using OS clock",
              nc::has_invariant_tsc() ? "yes" : "no");
  std::printf("ns per tick          : %.6f (%.3f GHz)\n", clk.ns_per_tick(), clk.ns_per_tick() > 0 ? 1.0 / clk.ns_per_tick() : 0.0);

  for (int rep = 0; rep < 3; ++rep) {
    const auto o = clk.measure_overhead(200000);
    std::printf("clock read overhead  : median %llu ns, min %llu ns\n", static_cast<unsigned long long>(o.median_ns),
                static_cast<unsigned long long>(o.min_ns));
  }

  // Drift: compare over one second.
  const uint64_t a0 = clk.now_ns(), s0 = nc::steady_ns();
  while (nc::steady_ns() - s0 < 1000000000ull) {
  }
  const double da = static_cast<double>(clk.now_ns() - a0), ds = static_cast<double>(nc::steady_ns() - s0);
  std::printf("drift vs OS clock    : %+.1f ppm over 1 s\n", (da - ds) / ds * 1e6);

  // Cost of recording into a histogram.
  nc::Histogram h;
  volatile uint64_t sink = 0;
  const uint64_t t0 = clk.now_ns();
  for (uint64_t i = 0; i < 20000000; ++i) h.record((i * 2654435761u) & 0xFFFFF);
  const uint64_t t1 = clk.now_ns();
  sink = h.count();
  (void)sink;
  std::printf("histogram record()   : %.2f ns per call\n", static_cast<double>(t1 - t0) / 20000000.0);
  return 0;
}
