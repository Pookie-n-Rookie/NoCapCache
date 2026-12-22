// The cache-cliff benchmark: per-step latency of the streaming engine as the number of instruments grows, for every
// cache method. Each instrument has its own cache; a trace says which instrument the next trade belongs to.
//
//   cliff_bench WEIGHTS [--events DIR DAY] [--counts 1,2,4,...] [--patterns rr,skew] [--methods all|0,3,5]
//                       [--csv FILE] [--seed N]
//
// Patterns: rr = round robin (worst case for a CPU cache); skew = independent draws weighted by each instrument's real
// trade count on DAY (scaled to N instruments, see access.hpp). Without --events the skew is a Zipf law with exponent 1.
// Token values are random: speed does not depend on them, and this benchmark says nothing about prediction quality.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "nc/access.hpp"
#include "nc/bench.hpp"
#include "nc/engine.hpp"
#include "nc/event_file.hpp"

namespace {

struct Method {
  const char* name;
  nc::CacheFormat fmt;
  bool paged;
  size_t page_slots;
  size_t budget;
};

const Method kMethods[] = {
    {"fp32", nc::CacheFormat::Fp32, false, 0, 0},
    {"int8 per head", nc::CacheFormat::Int8PerHead, false, 0, 0},
    {"int8 per trade", nc::CacheFormat::Int8PerToken, false, 0, 0},
    {"paged fp32 (16/page)", nc::CacheFormat::Fp32, true, 16, 0},
    {"paged int8 head (16/page)", nc::CacheFormat::Int8PerHead, true, 16, 0},
    {"budget 64, fp32", nc::CacheFormat::Fp32, false, 0, 64},
    {"budget 64, int8 head", nc::CacheFormat::Int8PerHead, false, 0, 64},
    {"budget 32, int8 trade", nc::CacheFormat::Int8PerToken, false, 0, 32},
};
constexpr size_t kNumMethods = sizeof(kMethods) / sizeof(kMethods[0]);

std::vector<size_t> parse_list(const std::string& s) {
  std::vector<size_t> v;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) v.push_back(static_cast<size_t>(std::strtoull(item.c_str(), nullptr, 10)));
  }
  return v;
}

std::vector<double> day_counts(const std::string& dir, const std::string& day) {
  namespace fs = std::filesystem;
  std::vector<std::string> paths;
  for (const auto& d : fs::directory_iterator(dir)) {
    if (!d.is_directory()) continue;
    const std::string sym = d.path().filename().string();
    const fs::path f = d.path() / (sym + "-" + day + ".nce");
    if (fs::exists(f)) paths.push_back(f.string());
  }
  std::sort(paths.begin(), paths.end());
  std::vector<double> c;
  for (const auto& p : paths) {
    nc::EventFileReader r;
    std::string err;
    if (r.open(p, &err)) c.push_back(static_cast<double>(r.header().count));
  }
  return c;
}

struct Result {
  size_t bytes_per_instrument = 0;
  nc::Histogram h;
  double steps_per_s = 0;
  bool ok = false;
};

Result run(nc::Engine& e, const Method& m, size_t n, const std::vector<uint32_t>& trace, const std::vector<nc::Token>& toks) {
  Result r;
  const nc::Clock& clk = nc::Clock::global();
  const size_t window = e.window();
  const size_t win = m.budget ? std::min(m.budget, window) : window;
  std::vector<nc::KvCache> flat;
  std::vector<nc::PagedCache> paged;
  std::shared_ptr<nc::PagePool> pool;
  if (m.paged) {
    size_t pb = 0;
    if (!e.page_bytes(m.fmt, m.page_slots, &pb)) return r;
    const size_t per = (win + m.page_slots - 1) / m.page_slots;
    pool = std::make_shared<nc::PagePool>();
    std::string err;
    if (!pool->init(pb, n * per, &err)) return std::fprintf(stderr, "pool: %s\n", err.c_str()), r;
    paged.resize(n);
    for (auto& c : paged)
      if (!e.make_paged_cache(c, pool, m.fmt, m.page_slots, nc::MemoryPolicy::ResetOnRefusal, m.budget)) return r;
  } else {
    flat.resize(n);
    for (auto& c : flat)
      if (!e.make_cache(c, m.fmt, m.budget)) return r;
  }
  float o[2];
  const size_t T = toks.size();
  // Fill every instrument's window so the timed part sees full caches.
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < win + 8; ++k) {
      const nc::Token& t = toks[(i * 7 + k) % T];
      if (m.paged) e.step(paged[i], t, o);
      else e.step(flat[i], t, o);
    }
  r.bytes_per_instrument = m.paged ? pool->bytes_total() / n : flat[0].bytes();
  const uint64_t overhead = clk.measure_overhead(20000).median_ns;
  volatile float sink = 0;
  const size_t warm = std::min<size_t>(trace.size() / 10, 20000);
  for (size_t k = 0; k < warm; ++k) {
    const uint32_t i = trace[k];
    if (m.paged) e.step(paged[i], toks[k % T], o);
    else e.step(flat[i], toks[k % T], o);
  }
  const uint64_t w0 = clk.now_ns();
  uint64_t busy = 0;
  for (size_t k = warm; k < trace.size(); ++k) {
    const uint32_t i = trace[k];
    const uint64_t t0 = clk.now_ns();
    if (m.paged) e.step(paged[i], toks[k % T], o);
    else e.step(flat[i], toks[k % T], o);
    const uint64_t t1 = clk.now_ns();
    const uint64_t d = t1 - t0;
    busy += d;
    r.h.record(d > overhead ? d - overhead : 0);
    sink = sink + o[0];
  }
  (void)w0;
  const size_t steps = trace.size() - warm;
  r.steps_per_s = busy ? static_cast<double>(steps) / (static_cast<double>(busy) / 1e9) : 0;
  r.ok = true;
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: see the top of cliff_bench.cpp\n"), 2;
  std::string events_dir, day, csv_path;
  std::vector<size_t> counts = {1, 2, 4, 8, 16, 32, 64, 128, 184, 256, 512, 1000, 2000, 5000, 10000};
  std::vector<std::string> patterns = {"rr", "skew"};
  std::vector<size_t> method_ids;
  uint64_t seed = 1;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--events" && i + 2 < argc) events_dir = argv[++i], day = argv[++i];
    else if (a == "--counts" && i + 1 < argc) counts = parse_list(argv[++i]);
    else if (a == "--patterns" && i + 1 < argc) {
      patterns.clear();
      std::stringstream ss(argv[++i]);
      std::string p;
      while (std::getline(ss, p, ',')) patterns.push_back(p);
    } else if (a == "--methods" && i + 1 < argc) {
      const std::string v = argv[++i];
      if (v != "all") method_ids = parse_list(v);
    } else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
    else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else return std::fprintf(stderr, "unknown argument %s\n", a.c_str()), 2;
  }
  if (method_ids.empty())
    for (size_t k = 0; k < kNumMethods; ++k) method_ids.push_back(k);

  nc::Weights w;
  std::string err;
  if (!nc::load_weights(argv[1], w, &err)) return std::fprintf(stderr, "weights: %s\n", err.c_str()), 1;
  nc::Engine e;
  if (!e.init(w, 512, &err)) return std::fprintf(stderr, "engine: %s\n", err.c_str()), 1;
  if (!nc::avx2_available()) return std::fprintf(stderr, "this benchmark needs AVX2\n"), 1;
  std::vector<double> base;
  if (!events_dir.empty()) base = day_counts(events_dir, day);
  const bool real_skew = !base.empty();
  std::printf("pinned: %s   tsc: %s   window=%zu   skew from: %s\n", nc::pin_to_core(2) ? "core 2" : "no",
              nc::Clock::global().uses_tsc() ? "yes" : "no", e.window(), real_skew ? ("real trade counts, " + std::to_string(base.size()) + " instruments").c_str() : "Zipf(1)");

  std::vector<nc::Token> toks(4096);
  nc::SplitMix64 rng(seed);
  for (auto& t : toks) {
    const uint64_t r = rng.next();
    t = {static_cast<uint8_t>(r % 17), static_cast<uint8_t>((r >> 8) % 16), static_cast<uint8_t>((r >> 16) % 12), static_cast<uint8_t>((r >> 24) % 2)};
  }
  FILE* csv = nullptr;
  if (!csv_path.empty()) {
    csv = std::fopen(csv_path.c_str(), "w");
    if (!csv) return std::fprintf(stderr, "cannot write %s\n", csv_path.c_str()), 1;
    std::fprintf(csv, "pattern,method,instruments,bytes_per_instrument,total_mib,p50_ns,p99_ns,p999_ns,mean_ns,msteps_per_s\n");
  }
  for (const std::string& pat : patterns) {
    std::printf("\n=== access pattern: %s ===\n", pat == "rr" ? "round robin" : "skewed");
    std::printf("%-26s %7s %10s %9s %8s %8s %8s %9s %9s\n", "method", "N", "B/instr", "total MiB", "p50 ns", "p99 ns", "p99.9 ns", "mean ns", "Msteps/s");
    for (size_t mi : method_ids) {
      if (mi >= kNumMethods) continue;
      const Method& m = kMethods[mi];
      for (size_t n : counts) {
        const size_t len = std::clamp<size_t>(50 * n, 200000, 500000);
        std::vector<uint32_t> trace;
        if (pat == "rr") trace = nc::round_robin_trace(n, len);
        else trace = nc::weighted_trace(real_skew ? nc::scaled_weights(base, n) : nc::zipf_weights(n, 1.0), len, seed + n);
        Result r = run(e, m, n, trace, toks);
        if (!r.ok) {
          std::printf("%-26s %7zu   (could not build)\n", m.name, n);
          continue;
        }
        const double mib = static_cast<double>(r.bytes_per_instrument) * static_cast<double>(n) / 1048576.0;
        std::printf("%-26s %7zu %10zu %9.2f %8llu %8llu %8llu %9.0f %9.3f\n", m.name, n, r.bytes_per_instrument, mib,
                    static_cast<unsigned long long>(r.h.percentile(50)), static_cast<unsigned long long>(r.h.percentile(99)),
                    static_cast<unsigned long long>(r.h.percentile(99.9)), r.h.mean(), r.steps_per_s / 1e6);
        std::fflush(stdout);
        if (csv)
          std::fprintf(csv, "%s,\"%s\",%zu,%zu,%.3f,%llu,%llu,%llu,%.1f,%.4f\n", pat.c_str(), m.name, n, r.bytes_per_instrument, mib,
                       static_cast<unsigned long long>(r.h.percentile(50)), static_cast<unsigned long long>(r.h.percentile(99)),
                       static_cast<unsigned long long>(r.h.percentile(99.9)), r.h.mean(), r.steps_per_s / 1e6);
      }
    }
  }
  if (csv) std::fclose(csv);
  return 0;
}
