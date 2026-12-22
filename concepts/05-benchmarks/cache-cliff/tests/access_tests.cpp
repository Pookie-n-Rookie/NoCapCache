#include <cmath>
#include <numeric>
#include <set>

#include "nc/access.hpp"
#include "nc/test.hpp"

using namespace nc;

NC_TEST(splitmix_is_deterministic_and_known) {
  SplitMix64 a(1), b(1), c(2);
  for (int i = 0; i < 100; ++i) NC_CHECK_EQ(a.next(), b.next());
  SplitMix64 d(1), e(2);
  NC_CHECK(d.next() != e.next());
  // first outputs of the reference splitmix64 with seed 1234567
  SplitMix64 r(1234567);
  NC_CHECK_EQ(r.next(), 6457827717110365317ull);
  NC_CHECK_EQ(r.next(), 3203168211198807973ull);
  (void)c;
}

NC_TEST(uniform_stays_in_the_unit_interval_and_is_roughly_flat) {
  SplitMix64 r(9);
  int bins[10] = {};
  for (int i = 0; i < 100000; ++i) {
    const double u = r.uniform();
    NC_CHECK(u >= 0.0 && u < 1.0);
    ++bins[static_cast<int>(u * 10)];
  }
  for (int b : bins) NC_CHECK(b > 9500 && b < 10500);
}

NC_TEST(round_robin_visits_everyone_in_order) {
  const auto t = round_robin_trace(5, 23);
  NC_CHECK_EQ(t.size(), 23u);
  for (size_t i = 0; i < t.size(); ++i) NC_CHECK_EQ(t[i], i % 5);
  NC_CHECK_EQ(round_robin_trace(1, 4)[3], 0u);
}

NC_TEST(weighted_draws_follow_the_weights) {
  const std::vector<double> w = {6, 3, 1, 0};
  const auto t = weighted_trace(w, 200000, 5);
  size_t c[4] = {};
  for (auto i : t) ++c[i];
  NC_CHECK(std::fabs(static_cast<double>(c[0]) / 200000 - 0.6) < 0.01);
  NC_CHECK(std::fabs(static_cast<double>(c[1]) / 200000 - 0.3) < 0.01);
  NC_CHECK(std::fabs(static_cast<double>(c[2]) / 200000 - 0.1) < 0.01);
  NC_CHECK_EQ(c[3], 0u);  // zero weight is never drawn
}

NC_TEST(weighted_trace_is_deterministic_and_seed_dependent) {
  const std::vector<double> w = {1, 2, 3, 4, 5};
  NC_CHECK(weighted_trace(w, 1000, 1) == weighted_trace(w, 1000, 1));
  NC_CHECK(weighted_trace(w, 1000, 1) != weighted_trace(w, 1000, 2));
}

NC_TEST(weighted_edge_cases) {
  NC_CHECK_EQ(weighted_trace({5.0}, 10, 1)[9], 0u);          // one instrument
  const auto t = weighted_trace({0.0, 0.0, 1.0}, 50, 1);      // all the weight on the last
  for (auto i : t) NC_CHECK_EQ(i, 2u);
  const auto neg = weighted_trace({-3.0, 1.0, 1.0}, 20000, 1);  // a negative weight counts as zero
  size_t n1 = 0;
  for (auto i : neg) {
    NC_CHECK(i == 1u || i == 2u);
    n1 += i == 1u;
  }
  NC_CHECK(n1 > 9500 && n1 < 10500);  // and the other two share the draws equally
  WeightedSampler s({1.0, 1.0});
  NC_CHECK_EQ(s.size(), 2u);
}

NC_TEST(every_index_is_in_range) {
  const auto w = zipf_weights(37, 1.0);
  for (auto i : weighted_trace(w, 50000, 3)) NC_CHECK(i < 37);
}

NC_TEST(zipf_weights_have_the_right_shape) {
  const auto w = zipf_weights(5, 1.0);
  NC_CHECK(std::fabs(w[0] - 1.0) < 1e-12);
  NC_CHECK(std::fabs(w[1] - 0.5) < 1e-12);
  NC_CHECK(std::fabs(w[4] - 0.2) < 1e-12);
  const auto w2 = zipf_weights(3, 2.0);
  NC_CHECK(std::fabs(w2[2] - 1.0 / 9.0) < 1e-12);
}

NC_TEST(scaled_weights_keep_the_real_shape) {
  const std::vector<double> base = {10, 40, 20, 30};
  // same size: unchanged
  NC_CHECK(scaled_weights(base, 4) == base);
  // bigger: the pattern repeats
  const auto up = scaled_weights(base, 10);
  NC_CHECK_EQ(up.size(), 10u);
  for (size_t j = 0; j < 10; ++j) NC_CHECK_EQ(up[j], base[j % 4]);
  // smaller: evenly spaced ranks of the sorted weights, busiest first
  const auto down = scaled_weights(base, 2);
  NC_CHECK_EQ(down.size(), 2u);
  NC_CHECK_EQ(down[0], 40.0);
  NC_CHECK_EQ(down[1], 20.0);
  const auto one = scaled_weights(base, 1);
  NC_CHECK_EQ(one[0], 40.0);
  const auto three = scaled_weights(base, 3);  // ranks 0, 1, 2 of 4 -> 40, 30, 20
  NC_CHECK_EQ(three[0], 40.0);
  NC_CHECK_EQ(three[1], 30.0);
  NC_CHECK_EQ(three[2], 20.0);
  // no base weights: equal weights
  const auto eq = scaled_weights({}, 3);
  NC_CHECK_EQ(eq.size(), 3u);
  NC_CHECK_EQ(eq[0], 1.0);
}

NC_TEST(scaled_up_draws_keep_the_skew_of_the_original) {
  const std::vector<double> base = {100, 10, 1};
  const auto w = scaled_weights(base, 300);
  const auto t = weighted_trace(w, 300000, 4);
  size_t first_group = 0, last_group = 0;
  for (auto i : t) {
    if (i % 3 == 0) ++first_group;
    if (i % 3 == 2) ++last_group;
  }
  NC_CHECK(first_group > 90 * last_group);
  NC_CHECK(first_group < 110 * last_group);
}
