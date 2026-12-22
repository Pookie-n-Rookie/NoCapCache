// Deliberately simple, slow reference versions. Readability beats speed here.
// Never edit an oracle to make a fast version pass.
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace nc::oracle {

// Exact percentile: sort everything, then take the value at rank ceil(p * n).
// p is given in parts per million (99.9 percent == 999000) so no floating point is involved.
inline uint64_t exact_percentile_ppm(std::vector<uint64_t> samples, uint64_t ppm) {
  if (samples.empty()) return 0;
  std::sort(samples.begin(), samples.end());
  const unsigned __int128 num = static_cast<unsigned __int128>(ppm) * samples.size();
  uint64_t rank = static_cast<uint64_t>((num + 999999) / 1000000);
  if (rank < 1) rank = 1;
  if (rank > samples.size()) rank = samples.size();
  return samples[rank - 1];
}

// Decimal text such as "27000.50" or "8.68E-4" -> integer count of 1e-8 units, using only string handling.
// The value must be exactly representable (nothing smaller than 1e-8) and below 1e10. Non-negative only.
// Mantissa: digits with at most one dot (up to 30 digits). Exponent: e or E, optional sign, 1 to 3 digits.
inline std::optional<int64_t> decimal_to_e8(std::string_view s) {
  const size_t epos = s.find_first_of("eE");
  std::string_view mant = s.substr(0, epos);
  int exp = 0;
  if (epos != std::string_view::npos) {
    std::string_view e = s.substr(epos + 1);
    bool neg = false;
    if (!e.empty() && (e[0] == '+' || e[0] == '-')) {
      neg = e[0] == '-';
      e.remove_prefix(1);
    }
    if (e.empty() || e.size() > 3) return std::nullopt;
    for (char c : e) {
      if (c < '0' || c > '9') return std::nullopt;
      exp = exp * 10 + (c - '0');
    }
    if (neg) exp = -exp;
  }
  std::string d;
  int frac = 0;
  bool dot = false;
  for (char c : mant) {
    if (c == '.') {
      if (dot) return std::nullopt;
      dot = true;
    } else if (c >= '0' && c <= '9') {
      d.push_back(c);
      if (dot) ++frac;
    } else {
      return std::nullopt;
    }
  }
  if (d.empty() || d.size() > 30) return std::nullopt;
  if (d.find_first_not_of('0') == std::string::npos) return 0;

  const int shift = 8 + exp - frac;  // value * 1e8 == d * 10^shift
  if (shift >= 0) {
    d.append(static_cast<size_t>(shift), '0');
  } else {
    const size_t drop = static_cast<size_t>(-shift);
    if (d.size() < drop) d.insert(0, drop - d.size(), '0');
    if (d.find_first_not_of('0', d.size() - drop) != std::string::npos) return std::nullopt;  // would lose precision
    d.erase(d.size() - drop);
  }
  const size_t first = d.find_first_not_of('0');
  if (first == std::string::npos) return 0;
  d.erase(0, first);
  if (d.size() > 18) return std::nullopt;  // 1e18 or more
  int64_t v = 0;
  for (char c : d) v = v * 10 + (c - '0');
  return v;
}

// Merge several already-sorted lists of (time, source, id) by sorting everything together.
using Key = std::tuple<uint64_t, uint32_t, uint64_t>;
inline std::vector<Key> sort_merge(const std::vector<std::vector<Key>>& lists) {
  std::vector<Key> all;
  for (const auto& l : lists) all.insert(all.end(), l.begin(), l.end());
  std::sort(all.begin(), all.end());
  return all;
}

}  // namespace nc::oracle
