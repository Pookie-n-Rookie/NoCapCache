// Benchmark helpers: pinning, closed-loop and open-loop (coordinated-omission-safe) runners, reporting.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

#include "nc/clock.hpp"
#include "nc/histogram.hpp"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace nc {

// Pin the calling thread to one logical CPU. Returns false if the OS refused.
inline bool pin_to_core(unsigned core) {
#if defined(_WIN32)
  return SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << core) != 0;
#elif defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core, &set);
  return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
  (void)core;
  return false;
#endif
}

// Closed loop: run fn back to back and time each call. Good for micro-benchmarks of a single step.
// Subtracts the measured clock overhead (never below zero).
template <class Fn>
Histogram run_closed_loop(const Clock& clk, unsigned warmup, unsigned iterations, Fn&& fn) {
  const uint64_t overhead = clk.measure_overhead(20000).median_ns;
  for (unsigned i = 0; i < warmup; ++i) fn();
  Histogram h;
  for (unsigned i = 0; i < iterations; ++i) {
    const uint64_t t0 = clk.now_ns();
    fn();
    const uint64_t t1 = clk.now_ns();
    const uint64_t d = t1 - t0;
    h.record(d > overhead ? d - overhead : 0);
  }
  return h;
}

// Open loop: request i is due at start + i * interval_ns whether or not earlier ones were slow.
// Latency is measured from the INTENDED start, so a stall makes every request that was due during it
// look late. This avoids coordinated omission.
template <class Fn>
Histogram run_open_loop(const Clock& clk, uint64_t interval_ns, unsigned iterations, Fn&& fn) {
  Histogram h;
  const uint64_t start = clk.now_ns() + 1000;
  for (unsigned i = 0; i < iterations; ++i) {
    const uint64_t intended = start + static_cast<uint64_t>(i) * interval_ns;
    while (clk.now_ns() < intended) {
    }
    fn();
    const uint64_t done = clk.now_ns();
    h.record(done - intended);
  }
  return h;
}

inline void print_summary(const std::string& name, const Histogram& h) {
  std::printf("%-28s n=%-9llu min=%-7llu p50=%-7llu p99=%-8llu p99.9=%-8llu max=%-10llu mean=%.1f (ns)\n", name.c_str(),
              static_cast<unsigned long long>(h.count()), static_cast<unsigned long long>(h.min()),
              static_cast<unsigned long long>(h.percentile(50)), static_cast<unsigned long long>(h.percentile(99)),
              static_cast<unsigned long long>(h.percentile(99.9)), static_cast<unsigned long long>(h.max()), h.mean());
}

}  // namespace nc
