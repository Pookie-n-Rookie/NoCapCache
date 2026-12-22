#include <cstdint>
#include <random>
#include <vector>

#include "nc/bench.hpp"
#include "nc/clock.hpp"
#include "nc/histogram.hpp"
#include "nc/oracle.hpp"
#include "nc/test.hpp"

using nc::Histogram;

// ---- bucket maths -------------------------------------------------------------------------

NC_TEST(bucket_exact_below_2048) {
  for (uint64_t v = 0; v < 2048; ++v) {
    NC_CHECK_EQ(Histogram::index_of(v), static_cast<size_t>(v));
    NC_CHECK_EQ(Histogram::upper_of(Histogram::index_of(v)), v);
  }
}

NC_TEST(bucket_edges) {
  NC_CHECK_EQ(Histogram::index_of(2047), 2047u);
  NC_CHECK_EQ(Histogram::index_of(2048), 2048u);
  NC_CHECK_EQ(Histogram::index_of(4095), 3071u);
  NC_CHECK_EQ(Histogram::index_of(4096), 3072u);
  NC_CHECK_EQ(Histogram::index_of(Histogram::kMaxValue), Histogram::kBuckets - 1);
  NC_CHECK_EQ(Histogram::upper_of(Histogram::kBuckets - 1), Histogram::kMaxValue);
}

NC_TEST(bucket_contains_value_with_bounded_error) {
  std::mt19937_64 rng(1);
  for (int i = 0; i < 200000; ++i) {
    const unsigned bits = 1 + static_cast<unsigned>(rng() % 47);
    const uint64_t v = rng() >> (64 - bits);
    const size_t idx = Histogram::index_of(v);
    const uint64_t up = Histogram::upper_of(idx);
    NC_CHECK(up >= v);
    NC_CHECK(up - v <= v / 1024);  // relative error at most 1/1024
    if (idx > 0) NC_CHECK(Histogram::upper_of(idx - 1) < v);  // value is not in the previous bucket
  }
}

NC_TEST(bucket_index_is_monotonic) {
  size_t last = 0;
  for (uint64_t v = 0; v < 5000000; v += 7) {
    const size_t i = Histogram::index_of(v);
    NC_CHECK(i >= last);
    last = i;
  }
}

// ---- histogram against the oracle ---------------------------------------------------------

static void check_against_oracle(const std::vector<uint64_t>& samples) {
  Histogram h;
  for (uint64_t s : samples) h.record(s);
  const uint64_t ppms[] = {0, 1, 10000, 500000, 900000, 990000, 999000, 999900, 999990, 1000000};
  for (uint64_t ppm : ppms) {
    const uint64_t truth = nc::oracle::exact_percentile_ppm(samples, ppm);
    const uint64_t got = h.percentile(static_cast<double>(ppm) / 10000.0);
    NC_CHECK(got >= truth);
    NC_CHECK(got - truth <= truth / 1024);
    if (truth < 2048) NC_CHECK_EQ(got, truth);
  }
}

NC_TEST(percentiles_match_oracle_uniform_small) {
  std::mt19937_64 rng(2);
  std::vector<uint64_t> v(50000);
  for (auto& x : v) x = rng() % 1500;
  check_against_oracle(v);
}

NC_TEST(percentiles_match_oracle_lognormal) {
  std::mt19937_64 rng(3);
  std::lognormal_distribution<double> d(7.0, 1.5);
  std::vector<uint64_t> v(100000);
  for (auto& x : v) x = static_cast<uint64_t>(d(rng));
  check_against_oracle(v);
}

NC_TEST(percentiles_match_oracle_heavy_tail_with_outliers) {
  std::mt19937_64 rng(4);
  std::vector<uint64_t> v(100000, 300);
  for (int i = 0; i < 50; ++i) v[rng() % v.size()] = 5000000 + rng() % 5000000;
  check_against_oracle(v);
}

NC_TEST(small_counts_rank_edges) {
  for (size_t n = 1; n <= 12; ++n) {
    std::vector<uint64_t> v;
    for (size_t i = 0; i < n; ++i) v.push_back(100 + 37 * i);
    check_against_oracle(v);
  }
}

NC_TEST(empty_and_single) {
  Histogram h;
  NC_CHECK_EQ(h.count(), 0u);
  NC_CHECK_EQ(h.percentile(50), 0u);
  NC_CHECK_EQ(h.min(), 0u);
  NC_CHECK_EQ(h.max(), 0u);
  h.record(1234);
  NC_CHECK_EQ(h.count(), 1u);
  NC_CHECK_EQ(h.percentile(0), 1234u);
  NC_CHECK_EQ(h.percentile(100), 1234u);
  NC_CHECK_EQ(h.min(), 1234u);
  NC_CHECK_EQ(h.max(), 1234u);
}

NC_TEST(values_above_max_are_clamped_not_lost) {
  Histogram h;
  h.record(Histogram::kMaxValue + 12345);
  NC_CHECK_EQ(h.count(), 1u);
  NC_CHECK_EQ(h.max(), Histogram::kMaxValue);
}

NC_TEST(mean_min_max_exact) {
  Histogram h;
  for (uint64_t v : {10u, 20u, 30u, 40u}) h.record(v);
  NC_CHECK_EQ(h.min(), 10u);
  NC_CHECK_EQ(h.max(), 40u);
  NC_CHECK(h.mean() == 25.0);
}

NC_TEST(merge_equals_recording_everything_in_one) {
  std::mt19937_64 rng(5);
  std::lognormal_distribution<double> d(6.0, 2.0);
  Histogram whole, a, b, c;
  for (int i = 0; i < 60000; ++i) {
    const uint64_t v = static_cast<uint64_t>(d(rng));
    whole.record(v);
    (i % 3 == 0 ? a : (i % 3 == 1 ? b : c)).record(v);
  }
  Histogram merged;
  merged.merge(a);
  merged.merge(Histogram{});  // merging an empty histogram changes nothing
  merged.merge(b);
  merged.merge(c);
  NC_CHECK_EQ(merged.count(), whole.count());
  NC_CHECK_EQ(merged.min(), whole.min());
  NC_CHECK_EQ(merged.max(), whole.max());
  NC_CHECK(merged.mean() == whole.mean());
  for (double p : {1.0, 50.0, 90.0, 99.0, 99.9, 100.0}) NC_CHECK_EQ(merged.percentile(p), whole.percentile(p));
}

NC_TEST(merge_into_empty_keeps_min) {
  Histogram a, b;
  b.record(500);
  b.record(900);
  a.merge(b);
  NC_CHECK_EQ(a.min(), 500u);
  NC_CHECK_EQ(a.max(), 900u);
}

NC_TEST(reset_clears_everything) {
  Histogram h;
  h.record(100);
  h.reset();
  NC_CHECK_EQ(h.count(), 0u);
  NC_CHECK_EQ(h.max(), 0u);
  NC_CHECK_EQ(h.percentile(50), 0u);
  h.record(7);
  NC_CHECK_EQ(h.min(), 7u);
}

// ---- clock --------------------------------------------------------------------------------

NC_TEST(clock_is_monotonic) {
  nc::Clock c(50);
  uint64_t last = c.now_ns();
  for (int i = 0; i < 1000000; ++i) {
    const uint64_t t = c.now_ns();
    NC_CHECK(t >= last);
    last = t;
  }
}

NC_TEST(clock_agrees_with_os_clock) {
  // A busy machine can disturb the 100 ms calibration itself, and a bad calibration stays bad for every later
  // measurement of that clock. So each attempt calibrates a fresh clock. Any single good attempt proves agreement.
  double best = 1.0;
  for (int attempt = 0; attempt < 5 && best >= 0.005; ++attempt) {
    nc::Clock c(100);
    const uint64_t a0 = c.now_ns(), s0 = nc::steady_ns();
    while (nc::steady_ns() - s0 < 150000000ull) {
    }
    const double da = static_cast<double>(c.now_ns() - a0);
    const double ds = static_cast<double>(nc::steady_ns() - s0);
    const double rel = (da > ds ? da - ds : ds - da) / ds;
    if (rel < best) best = rel;
  }
  NC_CHECK(best < 0.005);  // within half a percent over 150 ms
}

NC_TEST(clock_overhead_is_small) {
  nc::Clock c(50);
  const auto o = c.measure_overhead(200000);
  NC_CHECK(o.min_ns <= o.median_ns);
  NC_CHECK(o.median_ns < 500);  // a clock read is tens of ns; the median ignores rare interrupts
}

// ---- coordinated omission ------------------------------------------------------------------

NC_TEST(open_loop_exposes_a_stall_that_closed_loop_hides) {
  nc::Clock c(50);
  const unsigned n = 1000;
  unsigned calls = 0;
  auto stall_once = [&] {
    if (++calls == 10) {
      const uint64_t until = c.now_ns() + 2000000;  // stall for 2 ms
      while (c.now_ns() < until) {
      }
    }
  };
  calls = 0;
  Histogram closed = nc::run_closed_loop(c, 0, n, stall_once);
  calls = 0;
  Histogram open = nc::run_open_loop(c, 10000, n, stall_once);  // a request is due every 10 us
  NC_CHECK_EQ(closed.max() >= 1500000, true);   // the stall itself is seen
  NC_CHECK(closed.percentile(99) < 500000);     // but only one sample in a thousand
  NC_CHECK(open.percentile(90) > 500000);       // the requests that were due during the stall are late too
}

NC_TEST(percentile_never_exceeds_the_true_max) {
  for (uint64_t v : {2048u, 5000u, 123457u, 99999999u}) {
    Histogram h;
    h.record(v);
    NC_CHECK_EQ(h.percentile(100), v);  // the bucket top may be higher, the report must not be
    NC_CHECK_EQ(h.percentile(50), v);
  }
}

NC_TEST(reset_forgets_old_min_and_max) {
  Histogram h;
  h.record(100);
  h.record(9000);
  h.reset();
  h.record(200);
  NC_CHECK_EQ(h.min(), 200u);  // an old minimum of 100 must not survive the reset
  NC_CHECK_EQ(h.max(), 200u);
}

NC_TEST(closed_loop_subtracts_the_clock_overhead) {
  nc::Clock c(50);
  const uint64_t o = c.measure_overhead(50000).median_ns;
  Histogram h = nc::run_closed_loop(c, 1000, 100000, [] {});
  // An empty step measures about the overhead itself, so the corrected median must not exceed it.
  if (o > 0) NC_CHECK(h.percentile(50) <= o);
}

NC_TEST(overhead_summary_uses_median_and_min) {
  const auto o = nc::Clock::summarize({5, 1, 100000, 3, 2});  // sorted: 1 2 3 5 100000
  NC_CHECK_EQ(o.median_ns, 3u);   // not the 100000 outlier
  NC_CHECK_EQ(o.min_ns, 1u);
  const auto e = nc::Clock::summarize({});
  NC_CHECK_EQ(e.median_ns, 0u);
}
