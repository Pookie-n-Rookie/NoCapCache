// Measures the machine's own jitter: time an empty step millions of times and report the spread.
// Run it under WSL2 and natively on Windows to see how much the environment adds.
//   noise_bench [core] [iterations]
#include <cstdio>
#include <cstdlib>

#include "nc/bench.hpp"

int main(int argc, char** argv) {
  const unsigned core = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : 2;
  const unsigned iters = argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 20000000;
  std::printf("pinned to core %u: %s\n", core, nc::pin_to_core(core) ? "yes" : "no (OS refused)");

  const nc::Clock clk(300);
  std::printf("cycle counter: %s\n", clk.uses_tsc() ? "yes" : "no (OS clock)");

  // The 'work' is nothing, so every nanosecond above the clock floor is noise from the machine.
  nc::Histogram h;
  uint64_t over_1us = 0, over_10us = 0, over_100us = 0;
  uint64_t prev = clk.now_ns();
  for (unsigned i = 0; i < iters; ++i) {
    const uint64_t t = clk.now_ns();
    const uint64_t d = t - prev;  // time between consecutive reads of a spinning loop
    prev = t;
    h.record(d);
    over_1us += d > 1000;
    over_10us += d > 10000;
    over_100us += d > 100000;
  }
  nc::print_summary("gap between clock reads", h);
  std::printf("gaps over 1 us: %llu, over 10 us: %llu, over 100 us: %llu (of %u)\n",
              static_cast<unsigned long long>(over_1us), static_cast<unsigned long long>(over_10us),
              static_cast<unsigned long long>(over_100us), iters);
  return 0;
}
