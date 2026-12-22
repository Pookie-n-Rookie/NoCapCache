#include "nc/clock.hpp"

#include <algorithm>
#include <vector>

#if NC_X86
#include <cpuid.h>
#endif

namespace nc {

bool has_invariant_tsc() {
#if NC_X86
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (!__get_cpuid(0x80000000u, &a, &b, &c, &d) || a < 0x80000007u) return false;
  __get_cpuid(0x80000007u, &a, &b, &c, &d);
  return (d & (1u << 8)) != 0;
#else
  return false;
#endif
}

Clock::Clock(unsigned calibration_ms) {
#if NC_X86
  if (!has_invariant_tsc()) return;
  const uint64_t ns0 = steady_ns();
  const uint64_t t0 = __rdtsc();
  const uint64_t target = ns0 + static_cast<uint64_t>(calibration_ms) * 1000000ull;
  uint64_t ns1 = ns0;
  while ((ns1 = steady_ns()) < target) {
  }
  const uint64_t t1 = __rdtsc();
  if (t1 <= t0 || ns1 <= ns0) return;
  const double ns_per_tick = static_cast<double>(ns1 - ns0) / static_cast<double>(t1 - t0);
  ns_per_tick_q32_ = static_cast<uint64_t>(ns_per_tick * 4294967296.0);
  base_ticks_ = t1;
  base_ns_ = ns1;
  use_tsc_ = ns_per_tick_q32_ != 0;
#else
  (void)calibration_ms;
#endif
}

Clock::Overhead Clock::measure_overhead(unsigned samples) const {
  std::vector<uint64_t> d(samples);
  for (unsigned i = 0; i < samples; ++i) {
    const uint64_t a = now_ns();
    const uint64_t b = now_ns();
    d[i] = b - a;
  }
  return summarize(std::move(d));
}

Clock::Overhead Clock::summarize(std::vector<uint64_t> d) {
  if (d.empty()) return {0, 0};
  std::sort(d.begin(), d.end());
  return {d[d.size() / 2], d.front()};
}

const Clock& Clock::global() {
  static const Clock c;
  return c;
}

}  // namespace nc
