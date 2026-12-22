#include "nc/csv.hpp"

namespace nc {

static inline bool is_digit(char c) { return c >= '0' && c <= '9'; }

bool parse_decimal_e8(std::string_view s, int64_t& out) {
  // mantissa: digits with an optional dot; optional exponent: e or E, optional sign, 1 to 3 digits.
  const size_t n = s.size();
  size_t i = 0;
  unsigned __int128 digits = 0;
  int digit_count = 0, frac = 0;
  bool dot = false;
  for (; i < n; ++i) {
    const char c = s[i];
    if (is_digit(c)) {
      if (++digit_count > 30) return false;
      digits = digits * 10 + static_cast<unsigned>(c - '0');
      if (dot) ++frac;
    } else if (c == '.' && !dot) {
      dot = true;
    } else {
      break;
    }
  }
  if (digit_count == 0) return false;
  int exp = 0;
  if (i < n && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    bool neg = false;
    if (i < n && (s[i] == '+' || s[i] == '-')) neg = (s[i++] == '-');
    int exp_digits = 0;
    while (i < n && is_digit(s[i])) {
      if (++exp_digits > 3) return false;
      exp = exp * 10 + (s[i] - '0');
      ++i;
    }
    if (exp_digits == 0) return false;
    if (neg) exp = -exp;
  }
  if (i != n) return false;

  // value = digits * 10^(exp - frac); we want an integer count of 1e-8 units: digits * 10^shift.
  int shift = 8 + exp - frac;
  constexpr unsigned __int128 kLimit = static_cast<unsigned __int128>(1000000000000000000ull);  // 1e18
  if (digits == 0) {
    out = 0;
    return true;
  }
  for (; shift > 0; --shift) {
    digits *= 10;
    if (digits >= kLimit) return false;
  }
  for (; shift < 0; ++shift) {
    if (digits % 10 != 0) return false;  // would lose precision below 1e-8
    digits /= 10;
  }
  if (digits >= kLimit) return false;
  out = static_cast<int64_t>(digits);
  return true;
}

bool parse_u64(std::string_view s, uint64_t& out) {
  if (s.empty() || s.size() > 19) return false;
  uint64_t v = 0;
  for (char c : s) {
    if (!is_digit(c)) return false;
    v = v * 10 + static_cast<uint64_t>(c - '0');
  }
  out = v;
  return true;
}

bool parse_agg_trade_line(std::string_view line, Event& out) {
  if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
  std::string_view f[7];
  size_t start = 0;
  for (int k = 0; k < 7; ++k) {
    const size_t comma = line.find(',', start);
    if (k < 6) {
      if (comma == std::string_view::npos) return false;
      f[k] = line.substr(start, comma - start);
      start = comma + 1;
    } else {
      if (comma != std::string_view::npos) return false;  // more than 7 fields
      f[k] = line.substr(start);
    }
  }
  Event e{};
  uint64_t first_id = 0, last_id = 0;
  if (!parse_u64(f[0], e.agg_id)) return false;
  if (!parse_decimal_e8(f[1], e.price_e8)) return false;
  if (!parse_decimal_e8(f[2], e.qty_e8)) return false;
  if (!parse_u64(f[3], first_id) || !parse_u64(f[4], last_id)) return false;
  if (!parse_u64(f[5], e.ts_ms)) return false;
  if (f[6] == "true") {
    e.is_buyer_maker = 1;
  } else if (f[6] == "false") {
    e.is_buyer_maker = 0;
  } else {
    return false;
  }
  out = e;
  return true;
}

}  // namespace nc
