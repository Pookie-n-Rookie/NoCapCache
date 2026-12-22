// Which instrument the next trade belongs to, for the scale-up benchmarks.
//
//   round robin  instrument 0, 1, 2, ... N-1, 0, ...  Every instrument is touched once per lap, so between two visits to
//                the same instrument all the others are touched: the worst case for a CPU cache.
//   weighted     each trade belongs to instrument i with probability proportional to weights[i]. With the real per-day
//                trade counts as weights this keeps the real skew (a few very busy instruments, a long quiet tail), but
//                draws are independent, so it has none of the bursts of real time order. It is therefore a little
//                harsher on a CPU cache than the real stream.
// Everything is deterministic for a given seed.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <vector>

namespace nc {

class SplitMix64 {
 public:
  explicit SplitMix64(uint64_t seed) : s_(seed) {}
  uint64_t next() {
    uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  // Uniform in [0, 1) with 53 random bits.
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

 private:
  uint64_t s_;
};

// Weights for n instruments built from a measured set of weights.
//   n == base.size(): the same weights.
//   n  > base.size(): instrument j gets base[j % base.size()], so the shape of the skew is repeated.
//   n  < base.size(): the sorted weights are sampled at n evenly spaced ranks (busiest first), so a small run still
//                     contains a busy, a middling and a quiet instrument in the real proportions.
inline std::vector<double> scaled_weights(const std::vector<double>& base, size_t n) {
  std::vector<double> w(n);
  if (base.empty() || n == 0) return std::vector<double>(n, 1.0);
  if (n >= base.size()) {
    for (size_t j = 0; j < n; ++j) w[j] = base[j % base.size()];
    return w;
  }
  std::vector<double> sorted(base);
  std::sort(sorted.begin(), sorted.end(), std::greater<double>());
  for (size_t j = 0; j < n; ++j) w[j] = sorted[j * sorted.size() / n];
  return w;
}

// weights[i] = 1 / (i + 1)^s
inline std::vector<double> zipf_weights(size_t n, double s) {
  std::vector<double> w(n);
  for (size_t i = 0; i < n; ++i) w[i] = std::pow(static_cast<double>(i + 1), -s);
  return w;
}

// Draws instrument numbers with probability proportional to the weights (cumulative sums and a binary search).
class WeightedSampler {
 public:
  explicit WeightedSampler(const std::vector<double>& weights) {
    cum_.reserve(weights.size());
    double t = 0;
    for (double w : weights) cum_.push_back(t += (w > 0 ? w : 0));
    total_ = t;
  }
  size_t size() const { return cum_.size(); }
  size_t next(SplitMix64& rng) const {
    const double x = rng.uniform() * total_;
    const size_t i = static_cast<size_t>(std::upper_bound(cum_.begin(), cum_.end(), x) - cum_.begin());
    return i < cum_.size() ? i : cum_.size() - 1;
  }

 private:
  std::vector<double> cum_;
  double total_ = 0;
};

inline std::vector<uint32_t> round_robin_trace(size_t n, size_t length) {
  std::vector<uint32_t> t(length);
  for (size_t i = 0; i < length; ++i) t[i] = static_cast<uint32_t>(i % n);
  return t;
}

inline std::vector<uint32_t> weighted_trace(const std::vector<double>& weights, size_t length, uint64_t seed) {
  WeightedSampler s(weights);
  SplitMix64 rng(seed);
  std::vector<uint32_t> t(length);
  for (auto& x : t) x = static_cast<uint32_t>(s.next(rng));
  return t;
}

}  // namespace nc
