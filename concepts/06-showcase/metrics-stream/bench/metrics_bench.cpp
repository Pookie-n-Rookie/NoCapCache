// Does the metrics stream slow the hot path? Saturated throughput of one pinned worker with the stream off and on.
//
//   metrics_bench WEIGHTS [--trades 1500000] [--instruments 64] [--reps 7] [--worker-cpu 2] [--router-cpu 0]
//                 [--csv FILE]
//
// Settings run in rotation (off, every 4096, every 256, every 16 trades) so slow drift hits them all equally. Samples
// go to a real file through MetricsWriter (its thread is not pinned). Token values are random: speed only.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "nc/shard_server.hpp"

namespace {
struct Setting {
  const char* name;
  size_t every;
};
const Setting kSettings[] = {{"off", 0}, {"every 4096", 4096}, {"every 256", 256}, {"every 16", 16}};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: metrics_bench WEIGHTS [options]\n"), 2;
  size_t trades = 1500000, instruments = 64, reps = 7;
  int worker_cpu = 2, router_cpu = 0;
  std::string csv;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--trades") trades = std::strtoull(argv[i + 1], nullptr, 10);
    else if (a == "--instruments") instruments = std::strtoull(argv[i + 1], nullptr, 10);
    else if (a == "--reps") reps = std::strtoull(argv[i + 1], nullptr, 10);
    else if (a == "--worker-cpu") worker_cpu = std::atoi(argv[i + 1]);
    else if (a == "--router-cpu") router_cpu = std::atoi(argv[i + 1]);
    else if (a == "--csv") csv = argv[i + 1];
  }
  nc::Weights w;
  std::string err;
  if (!nc::load_weights(argv[1], w, &err)) return std::fprintf(stderr, "weights: %s\n", err.c_str()), 1;
  std::mt19937 rng(7);
  std::vector<nc::TradeEvent> stream(trades);
  for (size_t i = 0; i < trades; ++i)
    stream[i] = {static_cast<uint32_t>(rng() % instruments),
                 nc::Token{static_cast<uint8_t>(rng() % 17), static_cast<uint8_t>(rng() % 16), static_cast<uint8_t>(rng() % 12), static_cast<uint8_t>(rng() % 2)},
                 static_cast<uint32_t>(i), 0};
  nc::pin_to_core(static_cast<unsigned>(router_cpu));

  std::vector<std::vector<double>> rate(std::size(kSettings));
  std::vector<uint64_t> lines(std::size(kSettings), 0), lost(std::size(kSettings), 0);
  for (size_t rep = 0; rep < reps; ++rep)
    for (size_t s = 0; s < std::size(kSettings); ++s) {
      nc::ServerConfig cfg;
      cfg.workers = 1, cfg.instruments = instruments, cfg.cpus = {worker_cpu}, cfg.metrics_every = kSettings[s].every;
      cfg.metrics_capacity = 4096;
      nc::ShardServer srv;
      if (!srv.start(w, cfg, &err)) return std::fprintf(stderr, "start: %s\n", err.c_str()), 1;
      nc::MetricsWriter<nc::ShardServer> writer;
      if (kSettings[s].every && !writer.start(srv, "metrics_bench_out.jsonl", "bench", false)) return std::fprintf(stderr, "cannot write file\n"), 1;
      const uint64_t t0 = nc::Clock::global().now_ns();
      for (nc::TradeEvent ev : stream) {
        ev.t_ns = t0;
        while (!srv.submit(ev)) {
        }
      }
      srv.finish();
      const double secs = static_cast<double>(nc::Clock::global().now_ns() - t0) / 1e9;
      writer.stop();
      rate[s].push_back(static_cast<double>(trades) / secs);
      lines[s] = writer.lines(), lost[s] = srv.metrics_lost(0);
    }
  std::remove("metrics_bench_out.jsonl");
  std::printf("%-12s %14s %10s %10s %10s %8s\n", "setting", "median trades/s", "min", "max", "vs off", "lost");
  const double base = median(rate[0]);
  FILE* f = csv.empty() ? nullptr : std::fopen(csv.c_str(), "wb");
  if (f) std::fprintf(f, "setting,rep,trades_per_s,samples_written,samples_lost\n");
  for (size_t s = 0; s < std::size(kSettings); ++s) {
    const double m = median(rate[s]);
    std::printf("%-12s %14.0f %10.0f %10.0f %+9.1f%% %8llu\n", kSettings[s].name, m, *std::min_element(rate[s].begin(), rate[s].end()),
                *std::max_element(rate[s].begin(), rate[s].end()), (m / base - 1.0) * 100.0, static_cast<unsigned long long>(lost[s]));
    if (f)
      for (size_t r = 0; r < rate[s].size(); ++r) std::fprintf(f, "%s,%zu,%.0f,%llu,%llu\n", kSettings[s].name, r, rate[s][r], static_cast<unsigned long long>(lines[s]), static_cast<unsigned long long>(lost[s]));
  }
  if (f) std::fclose(f);
  return 0;
}
