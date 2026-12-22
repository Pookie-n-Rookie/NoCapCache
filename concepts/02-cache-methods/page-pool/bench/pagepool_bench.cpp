// Two measurements of the page pool.
//
//   pagepool_bench latency WEIGHTS
//     Per-step time of a full-window instrument with the flat cache and with paged caches of several page sizes,
//     plus what a step costs when it has to take a page from the pool.
//
//   pagepool_bench replay WEIGHTS EVENT_DIR DAY FORMAT PAGE_SLOTS POOL_PERCENT POLICY IDLE_SECONDS
//     Replays one day of real trades for every instrument in EVENT_DIR/SYMBOL/SYMBOL-DAY.nce, in global time order,
//     one paged cache per instrument, into a pool holding POOL_PERCENT of the pages that would give every
//     instrument a full window. The arrival times and the instruments are real; the token values are a cheap
//     stand-in (the pool does not look at them). POLICY is greedy, reset or reserve (see MemoryPolicy).
//     IDLE_SECONDS > 0 gives an instrument's pages back once it has had no trade for that long.
//     FORMAT is fp32, int8head or int8token.
//
//   pagepool_bench fill WEIGHTS FORMAT WINDOW
//     Actually fills a 64 MiB pool with instruments (each admitted with a full window of real steps) for several page
//     sizes, and compares with the flat cache. WINDOW 0 uses the model's window; another value overrides it, to see
//     what happens when the page size does not divide the window.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "nc/bench.hpp"
#include "nc/engine.hpp"
#include "nc/event_file.hpp"

namespace {

nc::CacheFormat parse_format(const std::string& s, bool* ok) {
  *ok = true;
  if (s == "fp32") return nc::CacheFormat::Fp32;
  if (s == "int8head") return nc::CacheFormat::Int8PerHead;
  if (s == "int8token") return nc::CacheFormat::Int8PerToken;
  *ok = false;
  return nc::CacheFormat::Fp32;
}
const char* name_of(nc::CacheFormat f) {
  return f == nc::CacheFormat::Fp32 ? "fp32" : (f == nc::CacheFormat::Int8PerHead ? "int8 per head" : "int8 per trade");
}

std::vector<nc::Token> random_tokens(size_t n) {
  std::vector<nc::Token> t(n);
  uint32_t s = 12345;
  auto next = [&] { return s = s * 1664525u + 1013904223u; };
  for (auto& x : t) x = {static_cast<uint8_t>((next() >> 8) % 17), static_cast<uint8_t>((next() >> 8) % 16), static_cast<uint8_t>((next() >> 8) % 12), static_cast<uint8_t>((next() >> 8) % 2)};
  return t;
}

int latency(nc::Engine& e) {
  const nc::Clock& clk = nc::Clock::global();
  std::printf("pinned: %s   tsc: %s   window=%zu\n", nc::pin_to_core(2) ? "core 2" : "no", clk.uses_tsc() ? "yes" : "no", e.window());
  const auto t = random_tokens(512);
  volatile float sink = 0;
  for (nc::CacheFormat fmt : {nc::CacheFormat::Fp32, nc::CacheFormat::Int8PerHead, nc::CacheFormat::Int8PerToken}) {
    std::printf("\n== %s, full window, one instrument, closed loop ==\n", name_of(fmt));
    {
      nc::KvCache c;
      e.make_cache(c, fmt);
      float o[2];
      for (size_t i = 0; i < 400; ++i) e.step(c, t[i], o);
      size_t k = 0;
      auto h = nc::run_closed_loop(clk, 200, 200000, [&] {
        e.step(c, t[k], o);
        k = (k + 1) & 511;
        sink = sink + o[0];
      });
      nc::print_summary("flat cache", h);
    }
    for (size_t P : {8, 16, 32, 64, 128}) {
      size_t bytes = 0;
      e.page_bytes(fmt, P, &bytes);
      auto pool = std::make_shared<nc::PagePool>();
      pool->init(bytes, 32, nullptr);
      nc::PagedCache c;
      e.make_paged_cache(c, pool, fmt, P);
      float o[2];
      for (size_t i = 0; i < 400; ++i) e.step(c, t[i], o);
      size_t k = 0;
      auto h = nc::run_closed_loop(clk, 200, 200000, [&] {
        e.step(c, t[k], o);
        k = (k + 1) & 511;
        sink = sink + o[0];
      });
      nc::print_summary("paged, " + std::to_string(P) + " slots/page", h);
    }
  }
  // The cost of taking a page: the first 128 steps of a cold instrument, split by whether the step took a page.
  std::printf("\n== steps that take a page vs steps that do not (fp32, cold instrument, first 128 trades, 20000 rounds) ==\n");
  for (size_t P : {8, 32, 128}) {
    size_t bytes = 0;
    e.page_bytes(nc::CacheFormat::Fp32, P, &bytes);
    auto pool = std::make_shared<nc::PagePool>();
    pool->init(bytes, 32, nullptr);
    nc::PagedCache c;
    e.make_paged_cache(c, pool, nc::CacheFormat::Fp32, P);
    nc::Histogram with_page, without;
    float o[2];
    for (int round = 0; round < 20000; ++round) {
      c.release();
      for (size_t i = 0; i < 128; ++i) {
        const uint64_t t0 = clk.now_ns();
        e.step(c, t[i], o);
        const uint64_t t1 = clk.now_ns();
        (i % P == 0 ? with_page : without).record(t1 - t0);
      }
    }
    nc::print_summary("takes a page, P=" + std::to_string(P), with_page);
    nc::print_summary("no new page,  P=" + std::to_string(P), without);
  }
  {
    nc::PagePool pool;
    pool.init(4096, 64, nullptr);
    uint32_t ids[64];
    nc::Histogram h;
    for (int round = 0; round < 20000; ++round) {
      const uint64_t t0 = clk.now_ns();
      for (auto& id : ids) id = pool.acquire();
      const uint64_t t1 = clk.now_ns();
      h.record((t1 - t0) / 64);
      for (auto id : ids) pool.release(id);
    }
    nc::print_summary("pool.acquire (4 KiB page), per page", h);
  }
  (void)sink;
  return 0;
}

const char* policy_name(nc::MemoryPolicy p) {
  return p == nc::MemoryPolicy::Greedy ? "greedy (keep what it has)" : (p == nc::MemoryPolicy::ResetOnRefusal ? "reset on refusal" : "reserve a full window");
}

int replay(nc::Engine& e, const std::string& dir, const std::string& day, nc::CacheFormat fmt, size_t P, double pool_percent,
           nc::MemoryPolicy policy, unsigned idle_s) {
  namespace fs = std::filesystem;
  std::vector<std::string> paths;
  for (const auto& d : fs::directory_iterator(dir)) {
    if (!d.is_directory()) continue;
    const std::string sym = d.path().filename().string();
    const fs::path f = d.path() / (sym + "-" + day + ".nce");
    if (fs::exists(f)) paths.push_back(f.string());
  }
  std::sort(paths.begin(), paths.end());
  const size_t N = paths.size();
  if (N == 0) return std::fprintf(stderr, "no event files for %s in %s\n", day.c_str(), dir.c_str()), 1;
  nc::MergeReader mr;
  std::string err;
  if (!mr.open(paths, &err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;

  size_t page_bytes = 0;
  if (!e.page_bytes(fmt, P, &page_bytes)) return std::fprintf(stderr, "bad page size\n"), 1;
  const size_t W = e.window();
  const size_t pages_full = (W + P - 1) / P;
  const size_t demand = N * pages_full;
  const size_t n_pages = std::max<size_t>(1, static_cast<size_t>(static_cast<double>(demand) * pool_percent / 100.0));
  auto pool_sp = std::make_shared<nc::PagePool>();
  nc::PagePool& pool = *pool_sp;
  if (!pool.init(page_bytes, n_pages, &err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
  std::vector<nc::PagedCache> caches(N);
  for (auto& c : caches)
    if (!e.make_paged_cache(c, pool_sp, fmt, P, policy)) return std::fprintf(stderr, "cannot make paged cache\n"), 1;
  nc::KvCache probe;
  e.make_cache(probe, fmt);

  std::printf("%zu instruments, %s, %zu trades per page (%zu B/page), %zu pages per full window\n", N, name_of(fmt), P, page_bytes, pages_full);
  std::printf("policy: %s; idle release: %s\n", policy_name(policy), idle_s ? (std::to_string(idle_s) + " s without a trade").c_str() : "off");
  std::printf("full demand %zu pages = %.2f MiB; pool %zu pages = %.2f MiB (%.0f%%); fixed blocks would take %.2f MiB\n\n", demand,
              static_cast<double>(demand * page_bytes) / 1048576.0, n_pages, static_cast<double>(n_pages * page_bytes) / 1048576.0, pool_percent,
              static_cast<double>(N * probe.bytes()) / 1048576.0);

  const uint64_t marks_s[] = {1, 10, 60, 300, 600, 1800, 3600, 21600, 43200};
  size_t mark = 0;
  uint64_t t0 = 0, cur_s = 0, ev = 0;
  bool first = true;
  std::vector<uint64_t> seen(N, 0), last_ms(N, 0), ring(N * W, 0), max_span_ms(N, 0);
  std::vector<uint8_t> ever_served(N, 0);
  uint64_t served = 0, refused = 0, full_answers = 0, idle_releases = 0, samples = 0;
  double sum_in_use = 0, sum_committed = 0;
  nc::Histogram span_ms;
  float o[2];
  std::printf("%10s %12s %14s %12s %12s\n", "event time", "instruments", "instruments", "pages in use", "bytes in use");
  std::printf("%10s %12s %14s %12s %12s\n", "(s)", "with trades", "full window", "", "(MiB)");
  const uint64_t wall0 = nc::Clock::global().now_ns();
  nc::MergedEvent me;
  auto print_mark = [&](uint64_t at_s) {
    size_t active = 0, warm = 0;
    for (size_t i = 0; i < N; ++i) {
      active += seen[i] > 0;
      warm += caches[i].tokens_seen() >= W;
    }
    std::printf("%10llu %12zu %14zu %12zu %12.2f\n", static_cast<unsigned long long>(at_s), active, warm, pool.in_use(),
                static_cast<double>(pool.in_use() * page_bytes) / 1048576.0);
  };
  while (mr.next(me)) {
    if (first) t0 = me.e.ts_ms, first = false;
    const uint64_t rel_s = (me.e.ts_ms - t0) / 1000;
    while (cur_s < rel_s) {  // one sweep per second of event time
      ++cur_s;
      if (idle_s) {
        const uint64_t now_ms = t0 + cur_s * 1000;
        for (size_t i = 0; i < N; ++i)
          if (caches[i].pages_held() > 0 && now_ms - last_ms[i] > static_cast<uint64_t>(idle_s) * 1000) caches[i].release(), ++idle_releases;
      }
      sum_in_use += static_cast<double>(pool.in_use()), sum_committed += static_cast<double>(pool.in_use() + pool.reserved()), ++samples;
      while (mark < sizeof(marks_s) / sizeof(marks_s[0]) && cur_s >= marks_s[mark]) print_mark(marks_s[mark++]);
    }
    const uint64_t h = me.e.agg_id * 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(me.e.price_e8);
    const nc::Token tok{static_cast<uint8_t>((h >> 20) % 17), static_cast<uint8_t>((h >> 30) % 16), static_cast<uint8_t>((h >> 40) % 12), me.e.is_buyer_maker};
    const size_t s = me.source;
    // how long the last W trades of this instrument span (a measure of how stale a full window is)
    uint64_t* r = &ring[s * W];
    if (seen[s] >= W) {
      const uint64_t span = me.e.ts_ms - r[seen[s] % W];
      span_ms.record(span);
      if (span > max_span_ms[s]) max_span_ms[s] = span;
    }
    r[seen[s] % W] = me.e.ts_ms;
    ++seen[s];
    last_ms[s] = me.e.ts_ms;
    if (e.step(caches[s], tok, o)) {
      ++served, ever_served[s] = 1;
      full_answers += caches[s].tokens_seen() >= W;
    } else {
      ++refused;
    }
    ++ev;
  }
  std::printf("%10s (end of day)\n", "");
  print_mark(cur_s);
  const double wall = static_cast<double>(nc::Clock::global().now_ns() - wall0) / 1e9;
  const uint64_t total = served + refused;
  size_t refused_inst = 0, never = 0, resets = 0, full_end = 0;
  for (size_t i = 0; i < N; ++i) {
    refused_inst += caches[i].refused_for_memory() > 0;
    never += !ever_served[i];
    resets += caches[i].memory_resets();
    full_end += caches[i].tokens_seen() >= W;
  }
  auto share = [&](uint64_t x) { return total ? 100.0 * static_cast<double>(x) / static_cast<double>(total) : 0.0; };
  std::printf("\ntrades %llu: served %llu, refused for lack of memory %llu (%.2f%%)\n", static_cast<unsigned long long>(total),
              static_cast<unsigned long long>(served), static_cast<unsigned long long>(refused), share(refused));
  std::printf("trades answered from a full window: %llu (%.2f%% of all trades)\n", static_cast<unsigned long long>(full_answers), share(full_answers));
  std::printf("instruments ever refused: %zu; never served at all: %zu; full window at the end: %zu\n", refused_inst, never, full_end);
  std::printf("history resets caused by refusals: %zu; idle releases: %llu\n", resets, static_cast<unsigned long long>(idle_releases));
  if (samples)
    std::printf("pages in use, averaged over event time: %.1f = %.2f MiB (peak %zu = %.2f MiB); in use plus promised: %.2f MiB\n",
                sum_in_use / static_cast<double>(samples), sum_in_use / static_cast<double>(samples) * static_cast<double>(page_bytes) / 1048576.0, pool.high_water(),
                static_cast<double>(pool.high_water() * page_bytes) / 1048576.0, sum_committed / static_cast<double>(samples) * static_cast<double>(page_bytes) / 1048576.0);
  if (span_ms.count()) {
    std::vector<uint64_t> worst(max_span_ms);
    std::sort(worst.begin(), worst.end());
    std::printf("time spanned by the last %zu trades (all instruments, every trade): p50 %.2f s, p99 %.1f s, p99.9 %.1f s, max %.0f s; "
                "instruments' worst: median %.0f s, max %.0f s\n",
                W, static_cast<double>(span_ms.percentile(50)) / 1e3, static_cast<double>(span_ms.percentile(99)) / 1e3,
                static_cast<double>(span_ms.percentile(99.9)) / 1e3, static_cast<double>(span_ms.max()) / 1e3, static_cast<double>(worst[N / 2]) / 1e3,
                static_cast<double>(worst[N - 1]) / 1e3);
  }
  std::printf("pool: high water %zu of %zu pages, failed acquires %zu; wall time %.1f s\n", pool.high_water(), n_pages, pool.failed_acquires(), wall);
  (void)ev;
  return 0;
}

// Fill a pool with instruments for real and count how many fit.
int fill(nc::Weights w, nc::CacheFormat fmt, size_t window_override) {
  if (window_override) w.window = static_cast<uint32_t>(window_override);
  nc::Engine e;
  std::string err;
  if (!e.init(w, 512, &err)) return std::fprintf(stderr, "engine: %s\n", err.c_str()), 1;
  const size_t W = e.window();
  const size_t budget = 64u << 20;
  const auto t = random_tokens(W + 72);
  nc::KvCache flat;
  e.make_cache(flat, fmt);
  const size_t flat_n = budget / flat.bytes();
  std::printf("%s, window %zu, 64 MiB pool\n", name_of(fmt), W);
  std::printf("flat cache: %zu bytes per instrument, %zu fit, %zu per GiB\n\n", flat.bytes(), flat_n, flat_n * 16);
  std::printf("%8s %10s %8s %14s %14s %8s %8s %10s\n", "trades/", "bytes per", "pages/", "bytes per", "bytes wasted", "waste", "fit in", "per GiB");
  std::printf("%8s %10s %8s %14s %14s %8s %8s %10s\n", "page", "page", "window", "instrument", "per instr.", "", "64 MiB", "");
  for (size_t P : {8, 16, 32, 48, 64, 128}) {
    size_t pb = 0;
    if (!e.page_bytes(fmt, P, &pb)) continue;
    const size_t n_pages = budget / pb;
    auto pool = std::make_shared<nc::PagePool>();
    if (!pool->init(pb, n_pages, &err)) continue;
    std::vector<nc::PagedCache> caches;
    float o[2];
    size_t admitted = 0;
    for (;; ++admitted) {
      caches.emplace_back();
      if (!e.make_paged_cache(caches.back(), pool, fmt, P, nc::MemoryPolicy::ReserveWindow)) break;
      bool ok = true;
      for (const nc::Token& tok : t) ok = e.step(caches.back(), tok, o) && ok;
      if (!ok) break;
      if (admitted > 200000) break;
    }
    const size_t held = admitted ? pool->in_use() / admitted : 0;  // pages per full instrument
    const size_t per = held * pb;
    const size_t ideal = W * (pb / P);
    std::printf("%8zu %10zu %8zu %14zu %14zu %7.1f%% %8zu %10zu\n", P, pb, held, per, per - ideal, 100.0 * static_cast<double>(per - ideal) / static_cast<double>(per),
                admitted, admitted * 16);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return std::fprintf(stderr, "usage: see the top of pagepool_bench.cpp\n"), 2;
  const std::string mode = argv[1];
  nc::Weights w;
  std::string err;
  if (!nc::load_weights(argv[2], w, &err)) return std::fprintf(stderr, "weights: %s\n", err.c_str()), 1;
  nc::Engine e;
  if (!e.init(w, 512, &err)) return std::fprintf(stderr, "engine: %s\n", err.c_str()), 1;
  if (!nc::avx2_available()) return std::fprintf(stderr, "this benchmark needs AVX2\n"), 1;
  if (mode == "latency") return latency(e);
  if (mode == "replay" && argc == 10) {
    bool ok = false;
    const nc::CacheFormat fmt = parse_format(argv[5], &ok);
    if (!ok) return std::fprintf(stderr, "format must be fp32, int8head or int8token\n"), 2;
    const std::string pol = argv[8];
    nc::MemoryPolicy policy;
    if (pol == "greedy") policy = nc::MemoryPolicy::Greedy;
    else if (pol == "reset") policy = nc::MemoryPolicy::ResetOnRefusal;
    else if (pol == "reserve") policy = nc::MemoryPolicy::ReserveWindow;
    else return std::fprintf(stderr, "policy must be greedy, reset or reserve\n"), 2;
    return replay(e, argv[3], argv[4], fmt, static_cast<size_t>(std::atoi(argv[6])), std::atof(argv[7]), policy, static_cast<unsigned>(std::atoi(argv[9])));
  }
  if (mode == "fill" && argc == 5) {
    bool ok = false;
    const nc::CacheFormat fmt = parse_format(argv[3], &ok);
    if (!ok) return std::fprintf(stderr, "format must be fp32, int8head or int8token\n"), 2;
    return fill(w, fmt, static_cast<size_t>(std::atoi(argv[4])));
  }
  return std::fprintf(stderr, "usage: see the top of pagepool_bench.cpp\n"), 2;
}
