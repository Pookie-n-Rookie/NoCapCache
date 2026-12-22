// Nanosecond clock. Uses the CPU cycle counter when it is invariant, else the OS monotonic clock.
#pragma once
#include <chrono>
#include <cstdint>
#include <vector>

#if defined(__x86_64__)
#include <x86intrin.h>
#define NC_X86 1
#else
#define NC_X86 0
#endif

namespace nc {

inline uint64_t steady_ns() {
  using namespace std::chrono;
  return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

// True if the CPU reports an invariant cycle counter (constant rate, not stopped in sleep states).
bool has_invariant_tsc();

class Clock {
 public:
  // calibration_ms: how long to compare the cycle counter against the OS clock.
  explicit Clock(unsigned calibration_ms = 200);

  // Nanoseconds on a monotonic timeline. Cheap: a counter read and a multiply when the TSC is used.
  uint64_t now_ns() const {
#if NC_X86
    if (use_tsc_) {
      const uint64_t t = __rdtsc() - base_ticks_;
      return base_ns_ + static_cast<uint64_t>((static_cast<unsigned __int128>(t) * ns_per_tick_q32_) >> 32);
    }
#endif
    return steady_ns();
  }

  bool uses_tsc() const { return use_tsc_; }
  double ns_per_tick() const { return static_cast<double>(ns_per_tick_q32_) / 4294967296.0; }

  // Cost of two back-to-back now_ns() reads, in ns. Median over many samples; also reports the minimum.
  struct Overhead {
    uint64_t median_ns;
    uint64_t min_ns;
  };
  Overhead measure_overhead(unsigned samples = 100000) const;
  // Median and minimum of a list of measured deltas (exposed so tests can feed known numbers).
  static Overhead summarize(std::vector<uint64_t> deltas);

  // Process-wide instance, calibrated on first use.
  static const Clock& global();

 private:
  bool use_tsc_ = false;
  uint64_t base_ticks_ = 0;
  uint64_t base_ns_ = 0;
  uint64_t ns_per_tick_q32_ = 0;  // nanoseconds per tick as a 32.32 fixed-point number
};

}  // namespace nc
