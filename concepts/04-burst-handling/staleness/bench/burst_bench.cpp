// Bursts: replay the real arrival pattern of a busy stretch of the test day through the sharded server, with
// conflation off and on, at several average loads, and measure latency, drops and staleness.
//
//   burst_bench WEIGHTS EVENTS_DIR DAY [--seconds 600] [--max-events 1500000] [--workers 4] [--loads 0.5,0.8,1.0,1.3]
//               [--assign hash|rr|balanced] [--format fp32|int8head|int8token] [--queue 4096] [--batch 1024] [--reps 1]
//               [--cpus 2,4,6,8,10] [--producer-cpu 0] [--csv FILE] [--seed N] [--metrics FILE] [--metrics-every 4096]
//   --metrics writes the live metrics stream (one JSON line per worker per window) of the first repetition of every
//   load and conflation setting, labelled "load<L>-on|off".
//
// 1. The busiest --seconds window of DAY (by number of trades) is found and its first --max-events trades are taken, in
//    exchange time order, each with its instrument.
// 2. The saturated rate of the server on those trades is measured (router pushes as fast as the queues accept).
// 3. For each load L the real timestamps are compressed so that the MEAN offered rate is L times the saturated rate. The
//    shape of the traffic (quiet stretches, rushes, which instruments are busy when) is the real one. A load below 1 still
//    contains rushes above the saturated rate; a load above 1 is overload.
// Token values are random: arrival times and instrument mix are real, the numbers inside the trades are not (speed only).
//
// Latency of a trade: from its scheduled arrival to the end of its step. Staleness: when an answer comes out, how many
// newer trades of the same instrument had already arrived (and so are not reflected in it).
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

std::vector<std::string> day_paths(const std::string& dir, const std::string& day) {
  namespace fs = std::filesystem;
  std::vector<std::string> paths;
  for (const auto& d : fs::directory_iterator(dir)) {
    if (!d.is_directory()) continue;
    const std::string sym = d.path().filename().string();
    const fs::path f = d.path() / (sym + "-" + day + ".nce");
    if (fs::exists(f)) paths.push_back(f.string());
  }
  std::sort(paths.begin(), paths.end());
  return paths;
}

struct Trade {
  uint64_t ts_ms;
  uint32_t instrument;
};

std::vector<double> parse_doubles(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ',')) v.push_back(std::atof(x.c_str()));
  return v;
}
std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> v;
  for (double d : parse_doubles(s)) v.push_back(static_cast<int>(d));
  return v;
}

struct Outcome {
  double run_seconds = 0;
  uint64_t processed = 0, dropped = 0;
  nc::Histogram lat;
  uint64_t answers = 0, stale_answers = 0;
  double mean_unreflected = 0;
  uint64_t max_unreflected = 0;
  bool ok = false;
};

// rate: compression of the real timeline; 0 = saturated (everything due at the instant it is submitted).
Outcome run_once(const nc::Weights& w, nc::ServerConfig cfg, const std::vector<Trade>& trades, const std::vector<nc::Token>& toks, double ns_per_real_ms, int producer_cpu,
                 const std::string& metrics_path = std::string(), const std::string& tag = std::string(), bool append = false) {
  Outcome o;
  cfg.record_capacity = trades.size();
  nc::ShardServer srv;
  std::string err;
  nc::pin_to_core(static_cast<unsigned>(producer_cpu));
  if (!metrics_path.empty()) cfg.metrics_capacity = 8192;
  if (!srv.start(w, cfg, &err)) return std::fprintf(stderr, "start: %s\n", err.c_str()), o;
  nc::MetricsWriter<nc::ShardServer> writer;
  if (!metrics_path.empty() && !writer.start(srv, metrics_path, tag, append)) return std::fprintf(stderr, "cannot write %s\n", metrics_path.c_str()), o;
  const nc::Clock& clk = nc::Clock::global();
  const size_t n = trades.size(), T = toks.size();
  std::vector<uint64_t> due(n);
  const uint64_t start = clk.now_ns() + 1000000;
  for (size_t k = 0; k < n; ++k) {
    if (ns_per_real_ms > 0) {
      due[k] = start + static_cast<uint64_t>(static_cast<double>(trades[k].ts_ms - trades[0].ts_ms) * ns_per_real_ms);
      while (clk.now_ns() < due[k]) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
    } else {
      due[k] = clk.now_ns();
    }
    const nc::TradeEvent ev{trades[k].instrument, toks[k % T], static_cast<uint32_t>(k), due[k]};
    while (!srv.submit(ev)) {
#if defined(__x86_64__)
      __builtin_ia32_pause();
#endif
    }
  }
  srv.finish();
  o.run_seconds = static_cast<double>(clk.now_ns() - start) / 1e9;
  writer.stop();

  // Per instrument: the due times of its trades in order, to count how many had arrived at any moment.
  size_t n_inst = 0;
  for (const Trade& t : trades) n_inst = std::max<size_t>(n_inst, t.instrument + 1);
  std::vector<std::vector<uint64_t>> by_inst(n_inst);
  std::vector<uint32_t> rank(n);
  for (size_t k = 0; k < n; ++k) {
    rank[k] = static_cast<uint32_t>(by_inst[trades[k].instrument].size());
    by_inst[trades[k].instrument].push_back(due[k]);
  }
  uint64_t unreflected_sum = 0;
  for (size_t wk = 0; wk < cfg.workers; ++wk) {
    const nc::WorkerStats& s = srv.stats(wk);
    o.processed += s.processed;
    o.dropped += s.dropped;
    for (const nc::Processed& p : s.log) {
      o.lat.record(p.done_ns > due[p.seq] ? p.done_ns - due[p.seq] : 0);
      const auto& v = by_inst[trades[p.seq].instrument];
      const size_t arrived = static_cast<size_t>(std::upper_bound(v.begin(), v.end(), p.done_ns) - v.begin());
      const uint64_t unref = arrived - (rank[p.seq] + 1);
      ++o.answers;
      if (unref) ++o.stale_answers;
      unreflected_sum += unref;
      o.max_unreflected = std::max(o.max_unreflected, unref);
    }
  }
  o.mean_unreflected = o.answers ? static_cast<double>(unreflected_sum) / static_cast<double>(o.answers) : 0;
  o.ok = (o.processed + o.dropped == n);
  return o;
}

std::string fmt_us(uint64_t ns) {
  char b[32];
  const double us = static_cast<double>(ns) / 1e3;
  if (us >= 10000) std::snprintf(b, sizeof b, "%.1fms", us / 1e3);
  else std::snprintf(b, sizeof b, "%.1f", us);
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) return std::fprintf(stderr, "usage: see the top of burst_bench.cpp\n"), 2;
  const std::string weights_path = argv[1], dir = argv[2], day = argv[3];
  size_t seconds = 600, max_events = 1500000, workers = 4, queue = 4096, batch = 1024, reps = 1;
  std::vector<double> loads = {0.5, 0.8, 1.0, 1.3};
  std::vector<int> cpus = {2, 4, 6, 8, 10};
  std::string assign_s = "balanced", fmt_s = "fp32", csv_path, metrics_path;
  size_t metrics_every = 4096;
  int producer_cpu = 0;
  uint64_t seed = 1;
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seconds" && i + 1 < argc) seconds = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--max-events" && i + 1 < argc) max_events = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--workers" && i + 1 < argc) workers = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--loads" && i + 1 < argc) loads = parse_doubles(argv[++i]);
    else if (a == "--assign" && i + 1 < argc) assign_s = argv[++i];
    else if (a == "--format" && i + 1 < argc) fmt_s = argv[++i];
    else if (a == "--queue" && i + 1 < argc) queue = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--batch" && i + 1 < argc) batch = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--reps" && i + 1 < argc) reps = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--cpus" && i + 1 < argc) cpus = parse_ints(argv[++i]);
    else if (a == "--producer-cpu" && i + 1 < argc) producer_cpu = std::atoi(argv[++i]);
    else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
    else if (a == "--metrics" && i + 1 < argc) metrics_path = argv[++i];
    else if (a == "--metrics-every" && i + 1 < argc) metrics_every = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else return std::fprintf(stderr, "unknown argument %s\n", a.c_str()), 2;
  }
  if (cpus.size() < workers) return std::fprintf(stderr, "need %zu cpus\n", workers), 2;
  nc::CacheFormat fmt = nc::CacheFormat::Fp32;
  if (fmt_s == "int8head") fmt = nc::CacheFormat::Int8PerHead;
  else if (fmt_s == "int8token") fmt = nc::CacheFormat::Int8PerToken;
  nc::Assignment assign = assign_s == "hash" ? nc::Assignment::Hash : assign_s == "rr" ? nc::Assignment::RoundRobin : nc::Assignment::Balanced;

  nc::Weights w;
  std::string err;
  if (!nc::load_weights(weights_path, w, &err)) return std::fprintf(stderr, "weights: %s\n", err.c_str()), 1;
  const std::vector<std::string> paths = day_paths(dir, day);
  if (paths.empty()) return std::fprintf(stderr, "no event files for %s\n", day.c_str()), 1;

  // Pass 1: trades per second over the whole day.
  std::vector<uint32_t> per_sec;
  uint64_t first_sec = 0;
  {
    nc::MergeReader mr;
    if (!mr.open(paths, &err)) return std::fprintf(stderr, "events: %s\n", err.c_str()), 1;
    nc::MergedEvent e;
    bool first = true;
    while (mr.next(e)) {
      const uint64_t s = e.e.ts_ms / 1000;
      if (first) first_sec = s, first = false;
      if (s - first_sec >= per_sec.size()) per_sec.resize(s - first_sec + 1, 0);
      ++per_sec[s - first_sec];
    }
  }
  // Busiest window.
  size_t best_start = 0;
  uint64_t best = 0, cur = 0;
  for (size_t i = 0; i < per_sec.size(); ++i) {
    cur += per_sec[i];
    if (i >= seconds) cur -= per_sec[i - seconds];
    if (i + 1 >= std::min(seconds, per_sec.size()) && cur > best) best = cur, best_start = i + 1 - std::min(seconds, per_sec.size());
  }
  const uint64_t win_start_ms = (first_sec + best_start) * 1000, win_end_ms = win_start_ms + seconds * 1000;
  // Pass 2: collect it.
  std::vector<Trade> trades;
  {
    nc::MergeReader mr;
    mr.open(paths, &err);
    nc::MergedEvent e;
    while (mr.next(e) && trades.size() < max_events) {
      if (e.e.ts_ms < win_start_ms) continue;
      if (e.e.ts_ms >= win_end_ms) break;
      trades.push_back({e.e.ts_ms, e.source});
    }
  }
  if (trades.size() < 1000) return std::fprintf(stderr, "window too small\n"), 1;
  const size_t n = trades.size(), n_inst = paths.size();
  const double span_ms = static_cast<double>(trades.back().ts_ms - trades.front().ts_ms);
  std::vector<double> load_hint(n_inst, 0.0);
  std::vector<uint32_t> per_real_sec;
  for (const Trade& t : trades) {
    load_hint[t.instrument] += 1;
    const size_t s = static_cast<size_t>((t.ts_ms - trades.front().ts_ms) / 1000);
    if (s >= per_real_sec.size()) per_real_sec.resize(s + 1, 0);
    ++per_real_sec[s];
  }
  const double mean_real_rate = static_cast<double>(n) / (span_ms / 1000.0);
  uint32_t peak_sec = 0;
  for (uint32_t c : per_real_sec) peak_sec = std::max(peak_sec, c);
  std::printf("window: real time %.0f s starting %llu s after the day began, %zu trades, %zu instruments\n", span_ms / 1000.0,
              static_cast<unsigned long long>(best_start), n, n_inst);
  std::printf("real mean rate %.0f trades/s, busiest second %u trades (%.1fx the mean)\n", mean_real_rate, peak_sec, peak_sec / mean_real_rate);

  std::vector<nc::Token> toks(4096);
  nc::SplitMix64 rng(seed);
  for (auto& t : toks) {
    const uint64_t x = rng.next();
    t = {static_cast<uint8_t>(x % 17), static_cast<uint8_t>((x >> 8) % 16), static_cast<uint8_t>((x >> 16) % 12), static_cast<uint8_t>((x >> 24) % 2)};
  }
  nc::ServerConfig cfg;
  cfg.workers = workers;
  cfg.instruments = n_inst;
  cfg.queue_capacity = queue;
  cfg.format = fmt;
  cfg.assignment = assign;
  cfg.load_hint = load_hint;
  cfg.cpus = cpus;
  cfg.conflate_batch = batch;

  // Saturated rate: the best of three runs without conflation.
  double capacity = 0;
  for (int r = 0; r < 3; ++r) {
    nc::ServerConfig c = cfg;
    const Outcome o = run_once(w, c, trades, toks, 0, producer_cpu);
    if (!o.ok) return std::fprintf(stderr, "saturated run lost trades\n"), 1;
    capacity = std::max(capacity, static_cast<double>(n) / o.run_seconds);
  }
  std::printf("%zu workers (%s assignment, %s), queue %zu, conflation batch %zu; saturated rate %.0f trades/s\n\n", workers, assign_s.c_str(), fmt_s.c_str(), queue, batch, capacity);

  bool metrics_started = false;  // the first run truncates the metrics file, later ones append
  FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
  if (csv) std::fprintf(csv, "load,rep,conflation,offered_per_s,dropped_pct,lat_p50_ns,lat_p99_ns,lat_p999_ns,lat_max_ns,stale_answers_pct,mean_unreflected,max_unreflected,run_s,schedule_s\n");
  std::printf("%5s %3s %-5s %10s %8s | %9s %9s %9s %9s | %9s %10s %7s | %8s\n", "load", "rep", "confl", "offered/s", "dropped", "lat p50", "p99", "p99.9", "max", "stale ans", "mean unref", "max", "run/sched");
  for (double L : loads) {
    const double rate = L * capacity;
    const double schedule_s = static_cast<double>(n) / rate;
    const double ns_per_real_ms = schedule_s * 1e9 / span_ms;
    for (size_t rep = 0; rep < reps; ++rep) {
      for (int on = 0; on < 2; ++on) {
        nc::ServerConfig c = cfg;
        c.conflation = on ? nc::Conflation::Latest : nc::Conflation::Off;
        const bool log_metrics = !metrics_path.empty() && rep == 0;
        if (log_metrics) c.metrics_every = metrics_every;
        char tag[48];
        std::snprintf(tag, sizeof tag, "load%.2f-%s", L, on ? "on" : "off");
        const Outcome o = run_once(w, c, trades, toks, ns_per_real_ms, producer_cpu, log_metrics ? metrics_path : std::string(), tag, metrics_started);
        if (log_metrics) metrics_started = true;
        if (!o.ok) return std::fprintf(stderr, "run lost trades\n"), 1;
        std::printf("%5.2f %3zu %-5s %10.0f %7.2f%% | %9s %9s %9s %9s | %8.2f%% %10.3f %7llu | %8.2f\n", L, rep, on ? "on" : "off", rate,
                    100.0 * static_cast<double>(o.dropped) / static_cast<double>(n), fmt_us(o.lat.percentile(50)).c_str(), fmt_us(o.lat.percentile(99)).c_str(),
                    fmt_us(o.lat.percentile(99.9)).c_str(), fmt_us(o.lat.max()).c_str(), 100.0 * static_cast<double>(o.stale_answers) / static_cast<double>(std::max<uint64_t>(1, o.answers)),
                    o.mean_unreflected, static_cast<unsigned long long>(o.max_unreflected), o.run_seconds / schedule_s);
        std::fflush(stdout);
        if (csv)
          std::fprintf(csv, "%.2f,%zu,%s,%.0f,%.4f,%llu,%llu,%llu,%llu,%.4f,%.5f,%llu,%.4f,%.4f\n", L, rep, on ? "on" : "off", rate,
                       100.0 * static_cast<double>(o.dropped) / static_cast<double>(n), static_cast<unsigned long long>(o.lat.percentile(50)),
                       static_cast<unsigned long long>(o.lat.percentile(99)), static_cast<unsigned long long>(o.lat.percentile(99.9)), static_cast<unsigned long long>(o.lat.max()),
                       100.0 * static_cast<double>(o.stale_answers) / static_cast<double>(std::max<uint64_t>(1, o.answers)), o.mean_unreflected,
                       static_cast<unsigned long long>(o.max_unreflected), o.run_seconds, schedule_s);
      }
    }
  }
  if (csv) std::fclose(csv);
  return 0;
}
