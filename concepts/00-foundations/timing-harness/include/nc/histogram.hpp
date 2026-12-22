// Fixed-memory latency histogram, in the style of HDR histograms.
//
// Values below 2048 are stored exactly. Above that, each power-of-two range is split into 1024
// sub-buckets, so the stored value is within 1/1024 (about 0.1 percent) of the real one.
// record() never allocates and never locks. Use one histogram per thread and merge at the end.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace nc {

class Histogram {
 public:
  static constexpr uint64_t kExactBelow = 2048;      // values below this are exact
  static constexpr unsigned kSubBuckets = 1024;      // per power-of-two range above that
  static constexpr unsigned kMaxShift = 37;          // largest range index
  static constexpr uint64_t kMaxValue = (uint64_t{kExactBelow} << kMaxShift) - 1;  // about 2^48 ns, 78 hours
  static constexpr size_t kBuckets = kExactBelow + static_cast<size_t>(kMaxShift) * kSubBuckets;

  Histogram() : counts_(kBuckets, 0) {}

  void record(uint64_t v) {
    if (v > kMaxValue) v = kMaxValue;
    ++counts_[index_of(v)];
    ++count_;
    sum_ += v;
    if (v < min_) min_ = v;
    if (v > max_) max_ = v;
  }

  void merge(const Histogram& o) {
    for (size_t i = 0; i < kBuckets; ++i) counts_[i] += o.counts_[i];
    count_ += o.count_;
    sum_ += o.sum_;
    if (o.count_ != 0) {
      min_ = std::min(min_, o.min_);
      max_ = std::max(max_, o.max_);
    }
  }

  void reset() {
    std::fill(counts_.begin(), counts_.end(), 0);
    count_ = 0;
    sum_ = 0;
    min_ = ~uint64_t{0};
    max_ = 0;
  }

  uint64_t count() const { return count_; }
  uint64_t min() const { return count_ ? min_ : 0; }
  uint64_t max() const { return max_; }
  double mean() const { return count_ ? static_cast<double>(sum_) / static_cast<double>(count_) : 0.0; }

  // Value at rank ceil(p/100 * count), rounded up to the top of its bucket (never above the true max).
  // p in [0, 100]. p is converted to parts per million so the rank is computed with integers only.
  uint64_t percentile(double p) const {
    if (count_ == 0) return 0;
    if (p < 0) p = 0;
    if (p > 100) p = 100;
    const uint64_t ppm = static_cast<uint64_t>(std::llround(p * 10000.0));
    const unsigned __int128 num = static_cast<unsigned __int128>(ppm) * count_;
    uint64_t rank = static_cast<uint64_t>((num + 999999) / 1000000);
    if (rank < 1) rank = 1;
    if (rank > count_) rank = count_;
    uint64_t seen = 0;
    for (size_t i = 0; i < kBuckets; ++i) {
      seen += counts_[i];
      if (seen >= rank) return std::min(upper_of(i), max_);
    }
    return max_;
  }

  // Exposed so tests can check the bucket maths directly.
  static size_t index_of(uint64_t v) {
    if (v < kExactBelow) return static_cast<size_t>(v);
    const unsigned msb = 63u - static_cast<unsigned>(__builtin_clzll(v));
    const unsigned shift = msb - 10u;  // v >> shift lies in [1024, 2047]
    return kExactBelow + static_cast<size_t>(shift - 1u) * kSubBuckets + static_cast<size_t>((v >> shift) - 1024u);
  }

  static uint64_t upper_of(size_t idx) {
    if (idx < kExactBelow) return idx;
    const size_t k = idx - kExactBelow;
    const unsigned shift = static_cast<unsigned>(k / kSubBuckets) + 1u;
    const uint64_t off = k % kSubBuckets;
    return ((1024u + off + 1u) << shift) - 1u;
  }

 private:
  std::vector<uint64_t> counts_;
  uint64_t count_ = 0;
  unsigned __int128 sum_ = 0;
  uint64_t min_ = ~uint64_t{0};
  uint64_t max_ = 0;
};

}  // namespace nc
