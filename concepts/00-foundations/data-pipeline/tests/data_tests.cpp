#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "nc/convert.hpp"
#include "nc/csv.hpp"
#include "nc/event_file.hpp"
#include "nc/oracle.hpp"
#include "nc/test.hpp"

namespace fs = std::filesystem;

// A fresh temporary directory per test, removed afterwards.
struct TempDir {
  fs::path p;
  TempDir() {
    static std::random_device rd;
    p = fs::temp_directory_path() / ("nc_data_test_" + std::to_string(rd()) + std::to_string(rd()));
    fs::create_directories(p);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(p, ec);
  }
  std::string file(const std::string& name) const { return (p / name).string(); }
};

static const char* kHeader = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n";

// ---- decimal parsing against the oracle -----------------------------------------------------

NC_TEST(decimal_matches_oracle_on_valid_random_input) {
  std::mt19937_64 rng(11);
  for (int i = 0; i < 200000; ++i) {
    std::string s;
    const int whole_digits = static_cast<int>(rng() % 11);   // 0..10
    const int frac_digits = static_cast<int>(rng() % 9);     // 0..8
    for (int k = 0; k < whole_digits; ++k) s.push_back(static_cast<char>('0' + rng() % 10));
    if (frac_digits > 0 || rng() % 4 == 0) s.push_back('.');
    for (int k = 0; k < frac_digits; ++k) s.push_back(static_cast<char>('0' + rng() % 10));
    int64_t got = -1;
    const bool ok = nc::parse_decimal_e8(s, got);
    const auto want = nc::oracle::decimal_to_e8(s);
    NC_CHECK_EQ(ok, want.has_value());
    if (ok && want) NC_CHECK_EQ(got, *want);
  }
}

NC_TEST(decimal_matches_oracle_on_garbage) {
  std::mt19937_64 rng(12);
  const std::string alphabet = "0123456789.-+eE x,";
  for (int i = 0; i < 200000; ++i) {
    std::string s;
    const int len = static_cast<int>(rng() % 14);
    for (int k = 0; k < len; ++k) s.push_back(alphabet[rng() % alphabet.size()]);
    int64_t got = -1;
    const bool ok = nc::parse_decimal_e8(s, got);
    const auto want = nc::oracle::decimal_to_e8(s);
    NC_CHECK_EQ(ok, want.has_value());
    if (ok && want) NC_CHECK_EQ(got, *want);
  }
}

NC_TEST(decimal_known_values) {
  int64_t v = 0;
  NC_CHECK(nc::parse_decimal_e8("27000.5", v));
  NC_CHECK_EQ(v, 2700050000000LL);
  NC_CHECK(nc::parse_decimal_e8("0.99911", v));
  NC_CHECK_EQ(v, 99911000LL);
  NC_CHECK(!nc::parse_decimal_e8("", v));
  NC_CHECK(nc::parse_decimal_e8("1e5", v));  // scientific notation is accepted when exact
  NC_CHECK_EQ(v, 10000000000000LL);
  NC_CHECK(!nc::parse_decimal_e8("12345678901", v));  // 11 whole digits
}

// ---- line parsing ---------------------------------------------------------------------------

NC_TEST(line_parses_a_real_binance_row) {
  nc::Event e;
  NC_CHECK(nc::parse_agg_trade_line("1419901,0.99911,311.0,2060689,2060689,1685923206358,true", e));
  NC_CHECK_EQ(e.agg_id, 1419901u);
  NC_CHECK_EQ(e.price_e8, 99911000LL);
  NC_CHECK_EQ(e.qty_e8, 31100000000LL);
  NC_CHECK_EQ(e.ts_ms, 1685923206358u);
  NC_CHECK_EQ(static_cast<int>(e.is_buyer_maker), 1);
  NC_CHECK(nc::parse_agg_trade_line("1429210,0.9991,49.0,2072856,2072856,1686009596845,false\r", e));  // CRLF
  NC_CHECK_EQ(static_cast<int>(e.is_buyer_maker), 0);
}

NC_TEST(line_rejects_malformed_rows) {
  nc::Event e;
  NC_CHECK(!nc::parse_agg_trade_line("", e));
  NC_CHECK(!nc::parse_agg_trade_line("1,2,3", e));                                           // too few fields
  NC_CHECK(!nc::parse_agg_trade_line("1,0.5,1.0,1,1,1685923206358,true,extra", e));          // too many
  NC_CHECK(!nc::parse_agg_trade_line("x,0.5,1.0,1,1,1685923206358,true", e));                // bad id
  NC_CHECK(!nc::parse_agg_trade_line("1,abc,1.0,1,1,1685923206358,true", e));                // bad price
  NC_CHECK(!nc::parse_agg_trade_line("1,0.5,1.0,1,1,1685923206358,maybe", e));               // bad flag
  NC_CHECK(!nc::parse_agg_trade_line("1,0.5,1.0,1,1,,true", e));                             // empty time
  NC_CHECK(!nc::parse_agg_trade_line("1,0.5,1.0,1,1,16859232063580000000000,true", e));      // too long
  NC_CHECK(!nc::parse_agg_trade_line(kHeader, e));                                           // the header line
}

// ---- conversion round trip ------------------------------------------------------------------

NC_TEST(convert_round_trip) {
  TempDir td;
  std::ostringstream csv;
  csv << kHeader;
  csv << "100,27000.5,0.001,1,1,1685923206000,true\n";
  csv << "101,27000.4,2.500,2,4,1685923206000,false\n";  // same millisecond, higher id
  csv << "102,27001.0,0.010,5,5,1685923206007,true\n";
  std::istringstream in(csv.str());
  const auto r = nc::convert_csv(in, "BTCUSDT", td.file("a.nce"));
  NC_CHECK(r.ok);
  NC_CHECK_EQ(r.rows, 3u);
  NC_CHECK_EQ(r.header_lines, 1u);

  nc::EventFileReader rd;
  std::string err;
  NC_CHECK(rd.open(td.file("a.nce"), &err));
  NC_CHECK_EQ(rd.header().count, 3u);
  NC_CHECK_EQ(std::string(rd.header().symbol), std::string("BTCUSDT"));
  nc::Event e;
  NC_CHECK(rd.next(e));
  NC_CHECK_EQ(e.agg_id, 100u);
  NC_CHECK_EQ(e.price_e8, 2700050000000LL);
  NC_CHECK_EQ(e.qty_e8, 100000LL);
  NC_CHECK(rd.next(e));
  NC_CHECK_EQ(e.agg_id, 101u);
  NC_CHECK_EQ(e.qty_e8, 250000000LL);
  NC_CHECK_EQ(static_cast<int>(e.is_buyer_maker), 0);
  NC_CHECK(rd.next(e));
  NC_CHECK_EQ(e.ts_ms, 1685923206007u);
  NC_CHECK(!rd.next(e));
}

NC_TEST(convert_works_without_a_header_line) {
  TempDir td;
  std::istringstream in("1,1.0,1.0,1,1,1000,true\n2,1.0,1.0,2,2,1001,false\n");
  const auto r = nc::convert_csv(in, "XUSDT", td.file("a.nce"));
  NC_CHECK(r.ok);
  NC_CHECK_EQ(r.rows, 2u);
  NC_CHECK_EQ(r.header_lines, 0u);
}

NC_TEST(convert_header_only_gives_zero_rows) {
  TempDir td;
  std::istringstream in(kHeader);
  const auto r = nc::convert_csv(in, "XUSDT", td.file("a.nce"));
  NC_CHECK(r.ok);
  NC_CHECK_EQ(r.rows, 0u);
  nc::EventFileReader rd;
  NC_CHECK(rd.open(td.file("a.nce"), nullptr));
  nc::Event e;
  NC_CHECK(!rd.next(e));
}

NC_TEST(convert_fails_on_out_of_order_rows) {
  TempDir td;
  std::istringstream in("1,1.0,1.0,1,1,2000,true\n2,1.0,1.0,2,2,1999,true\n");  // time goes backwards
  const auto r = nc::convert_csv(in, "XUSDT", td.file("a.nce"));
  NC_CHECK(!r.ok);
  NC_CHECK_EQ(r.out_of_order, 1u);
}

NC_TEST(convert_fails_when_same_time_has_decreasing_id) {
  TempDir td;
  std::istringstream in("5,1.0,1.0,1,1,2000,true\n4,1.0,1.0,2,2,2000,true\n");
  const auto r = nc::convert_csv(in, "XUSDT", td.file("a.nce"));
  NC_CHECK(!r.ok);
  NC_CHECK_EQ(r.out_of_order, 1u);
}

NC_TEST(convert_fails_on_bad_lines_and_counts_them) {
  TempDir td;
  std::istringstream in("1,1.0,1.0,1,1,1000,true\nnot a row\n3,1.0,1.0,3,3,1002,true\n");
  const auto r = nc::convert_csv(in, "XUSDT", td.file("a.nce"));
  NC_CHECK(!r.ok);
  NC_CHECK_EQ(r.bad_lines, 1u);
  NC_CHECK_EQ(r.rows, 2u);
}

NC_TEST(convert_rejects_bad_symbol) {
  TempDir td;
  std::istringstream in("1,1.0,1.0,1,1,1000,true\n");
  NC_CHECK(!nc::convert_csv(in, "", td.file("a.nce")).ok);
  std::istringstream in2("1,1.0,1.0,1,1,1000,true\n");
  NC_CHECK(!nc::convert_csv(in2, "WAYTOOLONGSYMBOLNAME", td.file("b.nce")).ok);
}

// ---- file validation ------------------------------------------------------------------------

static void write_valid_file(const std::string& path, int n) {
  nc::EventFileWriter w;
  std::string err;
  NC_CHECK(w.open(path, "TESTUSDT", &err));
  for (int i = 0; i < n; ++i) {
    nc::Event e{};
    e.ts_ms = 1000 + static_cast<uint64_t>(i);
    e.agg_id = static_cast<uint64_t>(i);
    NC_CHECK(w.append(e));
  }
  NC_CHECK(w.close(&err));
}

static std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static void spit(const std::string& path, const std::string& data) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(data.data(), static_cast<std::streamsize>(data.size()));
}

NC_TEST(reader_rejects_truncated_file) {
  TempDir td;
  write_valid_file(td.file("a.nce"), 10);
  std::string d = slurp(td.file("a.nce"));
  spit(td.file("t.nce"), d.substr(0, d.size() - 7));  // cut the last record in half
  nc::EventFileReader r;
  std::string err;
  NC_CHECK(!r.open(td.file("t.nce"), &err));
  NC_CHECK(!err.empty());
}

NC_TEST(reader_rejects_bad_magic_version_size_and_count) {
  TempDir td;
  write_valid_file(td.file("a.nce"), 4);
  const std::string good = slurp(td.file("a.nce"));
  {
    std::string d = good;
    d[0] = 'X';
    spit(td.file("m.nce"), d);
    nc::EventFileReader r;
    NC_CHECK(!r.open(td.file("m.nce"), nullptr));
  }
  {
    std::string d = good;
    d[8] = 9;  // version
    spit(td.file("v.nce"), d);
    nc::EventFileReader r;
    NC_CHECK(!r.open(td.file("v.nce"), nullptr));
  }
  {
    std::string d = good;
    d[12] = 41;  // record size
    spit(td.file("s.nce"), d);
    nc::EventFileReader r;
    NC_CHECK(!r.open(td.file("s.nce"), nullptr));
  }
  {
    std::string d = good;
    d[32] = 5;  // count says 5, file holds 4
    spit(td.file("c.nce"), d);
    nc::EventFileReader r;
    NC_CHECK(!r.open(td.file("c.nce"), nullptr));
  }
  {
    spit(td.file("short.nce"), good.substr(0, 20));  // shorter than the header
    nc::EventFileReader r;
    NC_CHECK(!r.open(td.file("short.nce"), nullptr));
  }
  nc::EventFileReader missing;
  NC_CHECK(!missing.open(td.file("nope.nce"), nullptr));
}

// ---- merge against the sort oracle ----------------------------------------------------------

using nc::oracle::Key;

static void check_merge(unsigned seed, int sources, int max_len, int ts_range) {
  TempDir td;
  std::mt19937_64 rng(seed);
  std::vector<std::vector<Key>> lists(static_cast<size_t>(sources));
  std::vector<std::string> paths;
  for (int s = 0; s < sources; ++s) {
    const int len = static_cast<int>(rng() % static_cast<uint64_t>(max_len + 1));  // may be empty
    std::vector<std::pair<uint64_t, uint64_t>> rows;
    uint64_t id = rng() % 1000;
    uint64_t ts = 1000;
    for (int i = 0; i < len; ++i) {
      ts += rng() % static_cast<uint64_t>(ts_range);  // many ties when ts_range is small
      id += 1 + rng() % 3;
      rows.push_back({ts, id});
    }
    const std::string path = td.file("s" + std::to_string(s) + ".nce");
    nc::EventFileWriter w;
    std::string err;
    NC_CHECK(w.open(path, "S" + std::to_string(s), &err));
    for (auto [t, a] : rows) {
      nc::Event e{};
      e.ts_ms = t;
      e.agg_id = a;
      w.append(e);
      lists[static_cast<size_t>(s)].push_back({t, static_cast<uint32_t>(s), a});
    }
    NC_CHECK(w.close(&err));
    paths.push_back(path);
  }
  const auto want = nc::oracle::sort_merge(lists);

  nc::MergeReader m;
  std::string err;
  NC_CHECK(m.open(paths, &err));
  nc::MergedEvent ev;
  size_t i = 0;
  while (m.next(ev)) {
    if (i >= want.size()) {
      NC_CHECK(false);
      break;
    }
    const Key got{ev.e.ts_ms, ev.source, ev.e.agg_id};
    NC_CHECK(got == want[i]);
    ++i;
  }
  NC_CHECK_EQ(i, want.size());
  NC_CHECK_EQ(m.order_violations(), 0u);
}

NC_TEST(merge_matches_sort_oracle_random) {
  for (unsigned seed = 1; seed <= 60; ++seed) check_merge(seed, 1 + static_cast<int>(seed % 20), 200, 50);
}

NC_TEST(merge_matches_sort_oracle_with_heavy_ties) {
  for (unsigned seed = 100; seed < 130; ++seed) check_merge(seed, 12, 150, 2);  // almost everything ties
}

NC_TEST(merge_of_no_files_and_of_empty_files) {
  TempDir td;
  nc::MergeReader none;
  NC_CHECK(none.open({}, nullptr));
  nc::MergedEvent ev;
  NC_CHECK(!none.next(ev));

  write_valid_file(td.file("e.nce"), 0);
  nc::MergeReader empty;
  NC_CHECK(empty.open({td.file("e.nce")}, nullptr));
  NC_CHECK(!empty.next(ev));
}

NC_TEST(merge_detects_a_file_that_goes_backwards) {
  TempDir td;
  nc::EventFileWriter w;
  std::string err;
  NC_CHECK(w.open(td.file("bad.nce"), "BADUSDT", &err));
  for (uint64_t t : {10u, 20u, 15u, 30u}) {  // 15 comes after 20
    nc::Event e{};
    e.ts_ms = t;
    e.agg_id = t;
    w.append(e);
  }
  NC_CHECK(w.close(&err));
  nc::MergeReader m;
  NC_CHECK(m.open({td.file("bad.nce")}, &err));
  nc::MergedEvent ev;
  while (m.next(ev)) {
  }
  NC_CHECK_EQ(m.order_violations(), 1u);
}

NC_TEST(merge_reports_a_missing_file) {
  TempDir td;
  write_valid_file(td.file("a.nce"), 3);
  nc::MergeReader m;
  std::string err;
  NC_CHECK(!m.open({td.file("a.nce"), td.file("missing.nce")}, &err));
  NC_CHECK(!err.empty());
}

NC_TEST(parsers_reject_boundary_cases) {
  int64_t v = 0;
  uint64_t u = 0;
  NC_CHECK(nc::parse_decimal_e8("0.12345678", v));    // 8 decimals is the limit
  NC_CHECK_EQ(v, 12345678LL);
  NC_CHECK(!nc::parse_decimal_e8("0.123456789", v));  // 9 decimals
  NC_CHECK(nc::parse_decimal_e8("9999999999", v));    // 10 whole digits is the limit
  NC_CHECK(nc::parse_u64("9999999999999999999", u));  // 19 digits fits
  NC_CHECK(!nc::parse_u64("18446744073709551615", u));  // 20 digits is refused
  NC_CHECK(!nc::parse_u64("", u));
  NC_CHECK(!nc::parse_u64("12a", u));
}

NC_TEST(reader_rejects_trailing_bytes) {
  TempDir td;
  write_valid_file(td.file("a.nce"), 4);
  spit(td.file("x.nce"), slurp(td.file("a.nce")) + "junk");
  nc::EventFileReader r;
  NC_CHECK(!r.open(td.file("x.nce"), nullptr));
}

NC_TEST(scientific_notation_known_values) {
  int64_t v = 0;
  NC_CHECK(nc::parse_decimal_e8("8.68E-4", v));  // a real price from Binance's files
  NC_CHECK_EQ(v, 86800LL);
  NC_CHECK(nc::parse_decimal_e8("8.68e-4", v));
  NC_CHECK_EQ(v, 86800LL);
  NC_CHECK(nc::parse_decimal_e8("1.5E+2", v));
  NC_CHECK_EQ(v, 15000000000LL);
  NC_CHECK(nc::parse_decimal_e8("5E-8", v));
  NC_CHECK_EQ(v, 5LL);
  NC_CHECK(nc::parse_decimal_e8("0E0", v));
  NC_CHECK_EQ(v, 0LL);
  NC_CHECK(nc::parse_decimal_e8("0.0000000100", v));  // extra trailing zeros are still exact
  NC_CHECK_EQ(v, 1LL);
  NC_CHECK(!nc::parse_decimal_e8("5E-9", v));         // below the 1e-8 resolution
  NC_CHECK(!nc::parse_decimal_e8("1e", v));
  NC_CHECK(!nc::parse_decimal_e8("e5", v));
  NC_CHECK(!nc::parse_decimal_e8("1e+", v));
  NC_CHECK(!nc::parse_decimal_e8("1e1000", v));       // 4 exponent digits
  NC_CHECK(!nc::parse_decimal_e8("1e10", v));         // 1e10 is the first value that is too big
  NC_CHECK(nc::parse_decimal_e8("9.99E9", v));
}

NC_TEST(scientific_notation_matches_oracle) {
  std::mt19937_64 rng(21);
  for (int i = 0; i < 200000; ++i) {
    std::string s;
    const int md = 1 + static_cast<int>(rng() % 8);
    const int dotpos = static_cast<int>(rng() % static_cast<uint64_t>(md + 1));
    for (int k = 0; k < md; ++k) {
      if (k == dotpos) s.push_back('.');
      s.push_back(static_cast<char>('0' + rng() % 10));
    }
    s.push_back(rng() % 2 ? 'e' : 'E');
    const int e = static_cast<int>(rng() % 17) - 12;  // -12 .. +4
    if (e < 0) s.push_back('-');
    else if (rng() % 2) s.push_back('+');
    s += std::to_string(e < 0 ? -e : e);
    int64_t got = -1;
    const bool ok = nc::parse_decimal_e8(s, got);
    const auto want = nc::oracle::decimal_to_e8(s);
    NC_CHECK_EQ(ok, want.has_value());
    if (ok && want) NC_CHECK_EQ(got, *want);
  }
}

NC_TEST(line_with_scientific_price_parses) {
  nc::Event e;
  NC_CHECK(nc::parse_agg_trade_line("64999020,8.68E-4,1097881.0,149040426,149040428,1685750400492,false", e));
  NC_CHECK_EQ(e.price_e8, 86800LL);
  NC_CHECK_EQ(e.qty_e8, 109788100000000LL);
}
