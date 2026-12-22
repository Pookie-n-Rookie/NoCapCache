// Core scaling: trades per second and latency as the number of worker threads grows from 1 to 5.
//
//   scale_bench WEIGHTS [--events DIR DAY] [--workers 1,2,3,4,5] [--instruments 184] [--events-count N]
//               [--format fp32|int8head|int8token] [--budget K] [--assign hash|rr|balanced|all] [--load 0.7]
//               [--producer-cpu 0] [--cpus 2,4,6,8,10] [--csv FILE] [--seed N]
//
// The router (this thread) is pinned to --producer-cpu, worker k to --cpus[k]. Instruments are picked by an access
// trace drawn with each instrument's real trade count on DAY as its weight (Zipf(1) without --events).
// Two runs per setting:
//   saturated  the router pushes as fast as the queues accept (waits when a queue is full): the maximum rate.
//   paced      the router keeps to a schedule at --load times the saturated rate and each trade's latency is measured from
//              its scheduled time, so any waiting in a queue counts (no coordinated omission).
// Token values are random: speed only.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "nc/access.hpp"
#include "nc/event_file.hpp"
#include "nc/shard_server.hpp"

namespace {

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

std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ',')) v.push_back(std::atoi(x.c_str()));
  return v;
}

const char* assign_name(nc::Assignment a) { return a == nc::Assignment::Hash ? "hash" : a == nc::Assignment::RoundRobin ? "rr" : "balanced"; }

struct Run {
  double seconds = 0, trades_per_s = 0, imbalance = 1;
  nc::Histogram e2e, step;
  std::vector<uint64_t> per_worker;
  bool ok = false;
};

// rate_per_s == 0: saturated. Otherwise paced at that rate.
Run run_once(const nc::Weights& w, nc::ServerConfig cfg, const std::vector<uint32_t>& trace, const std::vector<nc::Token>& toks, double rate_per_s,
             int producer_cpu) {
  Run r;
  nc::ShardServer srv;
  std::string err;
  nc::pin_to_core(static_cast<unsigned>(producer_cpu));
  if (!srv.start(w, cfg, &err)) return std::fprintf(stderr, "start: %s\n", err.c_str()), r;
  const nc::Clock& clk = nc::Clock::global();
  const size_t n = trace.size(), T = toks.size();
  const double ns_per_trade = rate_per_s > 0 ? 1e9 / rate_per_s : 0;
  const uint64_t start = clk.now_ns();
  for (size_t k = 0; k < n; ++k) {
    uint64_t due;
    if (rate_per_s > 0) {
      due = start + static_cast<uint64_t>(static_cast<double>(k) * ns_per_trade);
      while (clk.now_ns() < due) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
    } else {
      due = clk.now_ns();
    }
    const nc::TradeEvent ev{trace[k], toks[k % T], static_cast<uint32_t>(k), due};
    while (!srv.submit(ev)) {
#if defined(__x86_64__)
      __builtin_ia32_pause();
#endif
    }
  }
  srv.finish();
  const uint64_t end = clk.now_ns();
  r.seconds = static_cast<double>(end - start) / 1e9;
  uint64_t total = 0, mx = 0;
  for (size_t k = 0; k < cfg.workers; ++k) {
    const nc::WorkerStats& s = srv.stats(k);
    r.e2e.merge(s.e2e_ns);
    r.step.merge(s.step_ns);
    r.per_worker.push_back(s.processed);
    total += s.processed;
    mx = std::max(mx, s.processed);
  }
  r.trades_per_s = static_cast<double>(total) / r.seconds;
  r.imbalance = total ? static_cast<double>(mx) * static_cast<double>(cfg.workers) / static_cast<double>(total) : 1.0;
  r.ok = total == n;
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: see the top of scale_bench.cpp\n"), 2;
  std::string events_dir, day, csv_path, fmt_s = "fp32", assign_s = "hash";
  std::vector<int> workers = {1, 2, 3, 4, 5}, cpus = {2, 4, 6, 8, 10};
  size_t instruments = 184, n_events = 1500000, budget = 0;
  double load = 0.7;
  int producer_cpu = 0;
  uint64_t seed = 1;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--events" && i + 2 < argc) events_dir = argv[++i], day = argv[++i];
    else if (a == "--workers" && i + 1 < argc) workers = parse_ints(argv[++i]);
    else if (a == "--instruments" && i + 1 < argc) instruments = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--events-count" && i + 1 < argc) n_events = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--format" && i + 1 < argc) fmt_s = argv[++i];
    else if (a == "--budget" && i + 1 < argc) budget = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--assign" && i + 1 < argc) assign_s = argv[++i];
    else if (a == "--load" && i + 1 < argc) load = std::atof(argv[++i]);
    else if (a == "--producer-cpu" && i + 1 < argc) producer_cpu = std::atoi(argv[++i]);
    else if (a == "--cpus" && i + 1 < argc) cpus = parse_ints(argv[++i]);
    else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
    else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else return std::fprintf(stderr, "unknown argument %s\n", a.c_str()), 2;
  }
  nc::CacheFormat fmt = nc::CacheFormat::Fp32;
  if (fmt_s == "int8head") fmt = nc::CacheFormat::Int8PerHead;
  else if (fmt_s == "int8token") fmt = nc::CacheFormat::Int8PerToken;
  else if (fmt_s != "fp32") return std::fprintf(stderr, "unknown format\n"), 2;
  std::vector<nc::Assignment> assigns;
  if (assign_s == "hash" || assign_s == "all") assigns.push_back(nc::Assignment::Hash);
  if (assign_s == "rr" || assign_s == "all") assigns.push_back(nc::Assignment::RoundRobin);
  if (assign_s == "balanced" || assign_s == "all") assigns.push_back(nc::Assignment::Balanced);
  if (assigns.empty()) return std::fprintf(stderr, "unknown assignment\n"), 2;
  for (int k : workers)
    if (static_cast<size_t>(k) > cpus.size()) return std::fprintf(stderr, "need %d cpus for %d workers\n", k, k), 2;

  nc::Weights w;
  std::string err;
  if (!nc::load_weights(argv[1], w, &err)) return std::fprintf(stderr, "weights: %s\n", err.c_str()), 1;
  std::vector<double> base;
  if (!events_dir.empty()) base = day_counts(events_dir, day);
  const std::vector<double> weights = base.empty() ? nc::zipf_weights(instruments, 1.0) : nc::scaled_weights(base, instruments);
  const std::vector<uint32_t> trace = nc::weighted_trace(weights, n_events, seed);
  std::vector<nc::Token> toks(4096);
  nc::SplitMix64 rng(seed + 99);
  for (auto& t : toks) {
    const uint64_t x = rng.next();
    t = {static_cast<uint8_t>(x % 17), static_cast<uint8_t>((x >> 8) % 16), static_cast<uint8_t>((x >> 16) % 12), static_cast<uint8_t>((x >> 24) % 2)};
  }
  double top = 0, sum = 0;
  for (double x : weights) top = std::max(top, x), sum += x;
  std::printf("router cpu %d   worker cpus:", producer_cpu);
  for (int c : cpus) std::printf(" %d", c);
  std::printf("   %zu instruments (busiest has %.1f%% of trades)   %zu trades per run   format %s%s   load %.0f%%   skew from: %s\n\n", instruments,
              100.0 * top / sum, n_events, fmt_s.c_str(), budget ? (" budget " + std::to_string(budget)).c_str() : "", 100.0 * load,
              base.empty() ? "Zipf(1)" : "real trade counts");
  FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
  if (csv) std::fprintf(csv, "assign,workers,sat_trades_per_s,speedup,efficiency,imbalance,step_p50_ns,paced_trades_per_s,e2e_p50_ns,e2e_p99_ns,e2e_p999_ns,e2e_max_ns\n");
  for (nc::Assignment as : assigns) {
    std::printf("assignment: %s\n", assign_name(as));
    std::printf("%7s %14s %8s %10s %10s %10s | %12s %10s %10s %10s %10s\n", "workers", "sat trades/s", "speedup", "efficiency", "imbalance", "step p50", "paced /s",
                "e2e p50", "e2e p99", "e2e p99.9", "e2e max");
    double base_rate = 0;
    for (int W : workers) {
      nc::ServerConfig cfg;
      cfg.workers = static_cast<size_t>(W);
      cfg.instruments = instruments;
      cfg.format = fmt;
      cfg.budget = budget;
      cfg.assignment = as;
      cfg.load_hint = weights;
      cfg.cpus = cpus;
      const Run sat = run_once(w, cfg, trace, toks, 0, producer_cpu);
      if (!sat.ok) return std::fprintf(stderr, "saturated run lost trades\n"), 1;
      if (W == workers.front()) base_rate = sat.trades_per_s / static_cast<double>(workers.front());  // one worker's rate
      const double speedup = sat.trades_per_s / base_rate;
      const Run pc = run_once(w, cfg, trace, toks, sat.trades_per_s * load, producer_cpu);
      if (!pc.ok) return std::fprintf(stderr, "paced run lost trades\n"), 1;
      std::printf("%7d %14.0f %8.2f %9.0f%% %10.2f %10llu | %12.0f %10llu %10llu %10llu %10llu\n", W, sat.trades_per_s, speedup, 100.0 * speedup / W, sat.imbalance,
                  static_cast<unsigned long long>(sat.step.percentile(50)), pc.trades_per_s, static_cast<unsigned long long>(pc.e2e.percentile(50)),
                  static_cast<unsigned long long>(pc.e2e.percentile(99)), static_cast<unsigned long long>(pc.e2e.percentile(99.9)),
                  static_cast<unsigned long long>(pc.e2e.max()));
      std::fflush(stdout);
      if (csv)
        std::fprintf(csv, "%s,%d,%.0f,%.3f,%.3f,%.3f,%llu,%.0f,%llu,%llu,%llu,%llu\n", assign_name(as), W, sat.trades_per_s, speedup, speedup / W, sat.imbalance,
                     static_cast<unsigned long long>(sat.step.percentile(50)), pc.trades_per_s, static_cast<unsigned long long>(pc.e2e.percentile(50)),
                     static_cast<unsigned long long>(pc.e2e.percentile(99)), static_cast<unsigned long long>(pc.e2e.percentile(99.9)),
                     static_cast<unsigned long long>(pc.e2e.max()));
    }
    std::printf("\n");
  }
  if (csv) std::fclose(csv);
  return 0;
}
