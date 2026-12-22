#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "nc/shard_server.hpp"
#include "nc/test.hpp"

using namespace nc;

namespace {

struct Cfg {
  uint32_t d = 32, layers = 2, heads = 4, ff = 64, window = 128;
  double wstd = 0.5;  // spread of the random weights
};

void add(Weights& w, const std::string& name, std::vector<uint32_t> dims, std::mt19937& rng, double mean, double sd) {
  Tensor t;
  t.dims = dims;
  t.data.resize(t.numel());
  std::normal_distribution<double> g(mean, sd);
  for (auto& x : t.data) x = static_cast<float>(g(rng));
  w.tensors[name] = std::move(t);
}

Weights make_model(const Cfg& c, unsigned seed, bool zero = false) {
  std::mt19937 rng(seed);
  Weights w;
  w.model_type = kTransformer;
  w.d_model = c.d, w.n_layers = c.layers, w.n_heads = c.heads, w.d_ff = c.ff, w.window = c.window;
  w.vocab[0] = 17, w.vocab[1] = 16, w.vocab[2] = 12, w.vocab[3] = 2;
  w.y_mean = {0.9, 2.1};
  w.y_std = {0.5, 1.5};
  const double s = zero ? 0.0 : c.wstd, ls = zero ? 0.0 : 0.2;
  const uint32_t d = c.d, ff = c.ff;
  add(w, "embed.emb_price.weight", {17, d}, rng, 0, s);
  add(w, "embed.emb_size.weight", {16, d}, rng, 0, s);
  add(w, "embed.emb_dt.weight", {12, d}, rng, 0, s);
  add(w, "embed.emb_side.weight", {2, d}, rng, 0, s);
  for (uint32_t i = 0; i < c.layers; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    add(w, p + "ln1.weight", {d}, rng, zero ? 0 : 1, ls);
    add(w, p + "ln1.bias", {d}, rng, 0, ls);
    add(w, p + "qkv.weight", {3 * d, d}, rng, 0, s);
    add(w, p + "qkv.bias", {3 * d}, rng, 0, ls);
    add(w, p + "proj.weight", {d, d}, rng, 0, s);
    add(w, p + "proj.bias", {d}, rng, 0, ls);
    add(w, p + "ln2.weight", {d}, rng, zero ? 0 : 1, ls);
    add(w, p + "ln2.bias", {d}, rng, 0, ls);
    add(w, p + "fc1.weight", {ff, d}, rng, 0, s);
    add(w, p + "fc1.bias", {ff}, rng, 0, ls);
    add(w, p + "fc2.weight", {d, ff}, rng, 0, s);
    add(w, p + "fc2.bias", {d}, rng, 0, ls);
  }
  add(w, "ln_f.weight", {d}, rng, zero ? 0 : 1, ls);
  add(w, "ln_f.bias", {d}, rng, 0, ls);
  add(w, "head.weight", {2, d}, rng, 0, s);
  add(w, "head.bias", {2}, rng, 0, ls);
  if (zero) {
    w.tensors["head.bias"].data = {0.25f, -0.75f};
  }
  return w;
}


struct Trade {
  uint32_t inst;
  Token tok;
};

// A fixed random stream over `n_inst` instruments; instrument 0 is much busier than the rest.
std::vector<Trade> make_stream(size_t n_inst, size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<Trade> v(n);
  for (auto& t : v) {
    t.inst = (rng() % 3 == 0) ? 0 : static_cast<uint32_t>(rng() % n_inst);
    t.tok = Token{static_cast<uint8_t>(rng() % 17), static_cast<uint8_t>(rng() % 16), static_cast<uint8_t>(rng() % 12), static_cast<uint8_t>(rng() % 2)};
  }
  return v;
}

// One engine, one cache per instrument, trades in stream order: what the sharded server must reproduce exactly.
void sequential(const Weights& w, size_t n_inst, const std::vector<Trade>& s, CacheFormat fmt, size_t budget, std::vector<std::vector<float>>& last,
                std::vector<size_t>& counts) {
  Engine e;
  std::string err;
  NC_CHECK(e.init(w, 512, &err));
  std::vector<KvCache> c(n_inst);
  for (auto& k : c) NC_CHECK(e.make_cache(k, fmt, budget));
  last.assign(n_inst, {});
  counts.assign(n_inst, 0);
  float o[2];
  for (const Trade& t : s) {
    NC_CHECK(e.step(c[t.inst], t.tok, o));
    last[t.inst] = {o[0], o[1]};
    ++counts[t.inst];
  }
}

template <class Server>
void feed(Server& srv, const std::vector<Trade>& s) {
  uint64_t t = 1;
  uint32_t seq = 0;
  for (const Trade& x : s) {
    const TradeEvent ev{x.inst, x.tok, seq++, t++};
    while (!srv.submit(ev)) {
    }  // back-pressure: wait for room
  }
}

void sharded_equals_sequential(size_t workers, Assignment as, CacheFormat fmt, size_t budget, size_t queue_cap) {
  const Weights w = make_model(Cfg{}, 21);
  const size_t n_inst = 23;
  const auto stream = make_stream(n_inst, 6000, 5);
  std::vector<std::vector<float>> ref;
  std::vector<size_t> ref_counts;
  sequential(w, n_inst, stream, fmt, budget, ref, ref_counts);

  ServerConfig cfg;
  cfg.workers = workers;
  cfg.instruments = n_inst;
  cfg.queue_capacity = queue_cap;
  cfg.format = fmt;
  cfg.budget = budget;
  cfg.assignment = as;
  cfg.load_hint.assign(n_inst, 1.0);
  cfg.load_hint[0] = 1000.0;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  feed(srv, stream);
  srv.finish();

  size_t total = 0;
  for (size_t k = 0; k < workers; ++k) {
    size_t expect = 0;
    for (size_t i = 0; i < n_inst; ++i)
      if (srv.owner_of(static_cast<uint32_t>(i)) == k) expect += ref_counts[i];
    NC_CHECK_EQ(srv.stats(k).processed, static_cast<uint64_t>(expect));
    NC_CHECK_EQ(srv.stats(k).refused, uint64_t{0});
    NC_CHECK_EQ(srv.stats(k).step_ns.count(), static_cast<uint64_t>(expect));
    NC_CHECK_EQ(srv.stats(k).e2e_ns.count(), static_cast<uint64_t>(expect));
    total += srv.stats(k).processed;
  }
  NC_CHECK_EQ(total, stream.size());
  for (size_t i = 0; i < n_inst; ++i) {
    float o[2] = {0, 0};
    const bool seen = srv.last_output(static_cast<uint32_t>(i), o);
    NC_CHECK_EQ(seen, ref_counts[i] > 0);
    if (seen) {
      NC_CHECK(std::memcmp(o, ref[i].data(), sizeof o) == 0);  // bit for bit
    }
  }
}

}  // namespace

NC_TEST(hash_assignment_is_fixed_and_in_range) {
  ServerConfig c;
  c.workers = 5;
  c.instruments = 1000;
  const auto a = assign_instruments(c), b = assign_instruments(c);
  NC_CHECK(a == b);
  std::vector<size_t> n(5, 0);
  for (uint32_t o : a) {
    NC_CHECK(o < 5);
    ++n[o];
  }
  for (size_t k : n) NC_CHECK(k > 140 && k < 260);  // roughly even for 1000 instruments (expected 200 each)
  c.workers = 1;
  for (uint32_t o : assign_instruments(c)) NC_CHECK_EQ(o, uint32_t{0});
}

NC_TEST(round_robin_assignment_is_exact) {
  ServerConfig c;
  c.workers = 4;
  c.instruments = 10;
  c.assignment = Assignment::RoundRobin;
  const auto a = assign_instruments(c);
  for (size_t i = 0; i < 10; ++i) NC_CHECK_EQ(a[i], static_cast<uint32_t>(i % 4));
}

NC_TEST(balanced_assignment_spreads_the_load) {
  ServerConfig c;
  c.workers = 3;
  c.instruments = 7;
  c.assignment = Assignment::Balanced;
  c.load_hint = {100, 1, 90, 2, 80, 3, 4};
  const auto a = assign_instruments(c);
  // The three heavy ones go to three different workers; the light ones then join the least loaded.
  NC_CHECK(a[0] != a[2] && a[0] != a[4] && a[2] != a[4]);
  std::vector<double> load(3, 0.0);
  for (size_t i = 0; i < 7; ++i) load[a[i]] += c.load_hint[i];
  const double hi = *std::max_element(load.begin(), load.end()), lo = *std::min_element(load.begin(), load.end());
  NC_CHECK(hi - lo <= 20.0);
  // A hash split of the same load would be allowed to put two heavy ones together; here the largest worker is below 110.
  NC_CHECK(hi < 110.0);
}

NC_TEST(balanced_beats_hash_on_a_skewed_load) {
  ServerConfig c;
  c.workers = 4;
  c.instruments = 200;
  c.load_hint.resize(200);
  for (size_t i = 0; i < 200; ++i) c.load_hint[i] = 1000.0 / static_cast<double>(i + 1);  // Zipf
  auto worst = [&](Assignment as) {
    c.assignment = as;
    std::vector<double> load(4, 0.0);
    const auto a = assign_instruments(c);
    for (size_t i = 0; i < 200; ++i) load[a[i]] += c.load_hint[i];
    return *std::max_element(load.begin(), load.end());
  };
  NC_CHECK(worst(Assignment::Balanced) <= worst(Assignment::Hash));
  NC_CHECK(worst(Assignment::Balanced) <= worst(Assignment::RoundRobin));
}

NC_TEST(start_refuses_bad_configurations) {
  const Weights w = make_model(Cfg{}, 1);
  std::string err;
  ServerConfig c;
  c.workers = 0;
  { ShardServer s; NC_CHECK(!s.start(w, c, &err)); }
  c.workers = 2;
  c.instruments = 0;
  { ShardServer s; NC_CHECK(!s.start(w, c, &err)); }
  c.instruments = 4;
  c.cpus = {1};
  { ShardServer s; NC_CHECK(!s.start(w, c, &err)); }
  c.cpus.clear();
  c.assignment = Assignment::Balanced;
  { ShardServer s; NC_CHECK(!s.start(w, c, &err)); }  // no load hint
  c.assignment = Assignment::Hash;
  Weights bad;  // an empty model cannot be served; the failure must come back as an error, not a hang
  { ShardServer s; NC_CHECK(!s.start(bad, c, &err)); NC_CHECK(!err.empty()); }
}

NC_TEST(one_worker_equals_sequential) { sharded_equals_sequential(1, Assignment::Hash, CacheFormat::Fp32, 0, 4096); }
NC_TEST(three_workers_equal_sequential_fp32) { sharded_equals_sequential(3, Assignment::Hash, CacheFormat::Fp32, 0, 4096); }
NC_TEST(four_workers_equal_sequential_int8_head) { sharded_equals_sequential(4, Assignment::RoundRobin, CacheFormat::Int8PerHead, 0, 4096); }
NC_TEST(five_workers_equal_sequential_balanced_int8_token_budget) { sharded_equals_sequential(5, Assignment::Balanced, CacheFormat::Int8PerToken, 48, 4096); }
NC_TEST(tiny_queues_still_deliver_everything_in_order) { sharded_equals_sequential(3, Assignment::Hash, CacheFormat::Fp32, 0, 2); }

NC_TEST(pinned_workers_work) {
  const Weights w = make_model(Cfg{}, 2);
  ServerConfig c;
  c.workers = 2;
  c.instruments = 6;
  c.cpus = {0, 1};
  ShardServer s;
  std::string err;
  NC_CHECK(s.start(w, c, &err));
  feed(s, make_stream(6, 300, 9));
  s.finish();
  NC_CHECK_EQ(s.stats(0).processed + s.stats(1).processed, uint64_t{300});
}

NC_TEST(timing_can_be_switched_off) {
  const Weights w = make_model(Cfg{}, 3);
  ServerConfig c;
  c.workers = 2;
  c.instruments = 5;
  c.measure = false;
  ShardServer s;
  std::string err;
  NC_CHECK(s.start(w, c, &err));
  feed(s, make_stream(5, 400, 4));
  s.finish();
  NC_CHECK_EQ(s.stats(0).processed + s.stats(1).processed, uint64_t{400});
  NC_CHECK_EQ(s.stats(0).step_ns.count(), uint64_t{0});
  NC_CHECK_EQ(s.stats(1).e2e_ns.count(), uint64_t{0});
}

NC_TEST(finish_is_idempotent_and_the_destructor_cleans_up) {
  const Weights w = make_model(Cfg{}, 4);
  ServerConfig c;
  c.workers = 2;
  c.instruments = 3;
  std::string err;
  {
    ShardServer s;
    NC_CHECK(s.start(w, c, &err));
    feed(s, make_stream(3, 50, 1));
    s.finish();
    s.finish();
  }
  {
    ShardServer s;  // never finished explicitly
    NC_CHECK(s.start(w, c, &err));
    feed(s, make_stream(3, 50, 2));
  }
}

NC_TEST(an_instrument_with_no_trades_reports_nothing) {
  const Weights w = make_model(Cfg{}, 5);
  ServerConfig c;
  c.workers = 2;
  c.instruments = 4;
  ShardServer s;
  std::string err;
  NC_CHECK(s.start(w, c, &err));
  const TradeEvent ev{1, Token{8, 3, 4, 0}, 0, 1};
  while (!s.submit(ev)) {
  }
  s.finish();
  float o[2];
  NC_CHECK(s.last_output(1, o));
  NC_CHECK(!s.last_output(0, o));
  NC_CHECK(!s.last_output(3, o));
}

NC_TEST(workers_really_run_on_the_cpu_they_were_given) {
  if (std::thread::hardware_concurrency() < 3) return;
  const Weights w = make_model(Cfg{}, 6);
  ServerConfig c;
  c.workers = 2;
  c.instruments = 4;
  c.cpus = {1, 2};
  ShardServer s;
  std::string err;
  NC_CHECK(s.start(w, c, &err));
  feed(s, make_stream(4, 200, 7));
  s.finish();
  NC_CHECK_EQ(s.stats(0).cpu, 1);
  NC_CHECK_EQ(s.stats(1).cpu, 2);
}

NC_TEST(end_to_end_time_counts_from_the_event_timestamp_and_includes_the_step) {
  const Weights w = make_model(Cfg{}, 7);
  ServerConfig c;
  c.workers = 1;
  c.instruments = 2;
  ShardServer s;
  std::string err;
  NC_CHECK(s.start(w, c, &err));
  const uint64_t now = Clock::global().now_ns();
  const TradeEvent ev{0, Token{8, 3, 4, 0}, 0, now - 5000000};  // due 5 ms ago
  while (!s.submit(ev)) {
  }
  s.finish();
  const WorkerStats& st = s.stats(0);
  NC_CHECK_EQ(st.e2e_ns.count(), uint64_t{1});
  NC_CHECK(st.e2e_ns.min() >= 5000000);          // at least the 5 ms it was already late
  NC_CHECK(st.e2e_ns.min() < 500000000);         // and not garbage
  NC_CHECK(st.step_ns.min() > 0);                // the step itself takes time
  NC_CHECK(st.step_ns.max() < st.e2e_ns.min());  // and is much shorter than the lateness
}

NC_TEST(a_trade_queued_just_before_finish_is_never_lost) {
  // The last trade is pushed and finish() called at once, many times over, so the worker is sometimes between
  // "queue looks empty" and "done flag set" when they happen.
  const Weights w = make_model(Cfg{}, 8);
  ServerConfig c;
  c.workers = 1;
  c.instruments = 2;
  c.measure = false;
  std::string err;
  for (int rep = 0; rep < 150; ++rep) {
    ShardServer s;
    NC_CHECK(s.start(w, c, &err));
    for (int k = 0; k < 4; ++k) {
      const TradeEvent ev{static_cast<uint32_t>(k % 2), Token{8, 3, 4, 0}, 0, 1};
      while (!s.submit(ev)) {
      }
    }
    s.finish();
    NC_CHECK_EQ(s.stats(0).processed, uint64_t{4});
  }
}

// ---------------------------------------------------------------- conflation

namespace {
struct E {
  uint32_t instrument;
};
}  // namespace

NC_TEST(conflator_keeps_exactly_the_newest_trade_of_each_instrument) {
  nc::Conflator c(5);
  const E ev[] = {{0}, {1}, {0}, {2}, {0}, {1}, {3}};
  uint8_t keep[7];
  const size_t kept = c.select(ev, 7, keep);
  // instrument 0: newest is index 4; instrument 1: index 5; instrument 2: index 3; instrument 3: index 6
  const uint8_t want[] = {0, 0, 0, 1, 1, 1, 1};
  for (size_t i = 0; i < 7; ++i) NC_CHECK_EQ(keep[i], want[i]);
  NC_CHECK_EQ(kept, size_t{4});
}

NC_TEST(conflator_batches_are_independent_and_a_single_trade_is_always_kept) {
  nc::Conflator c(3);
  uint8_t keep[4];
  const E a[] = {{1}, {1}};
  NC_CHECK_EQ(c.select(a, 2, keep), size_t{1});
  NC_CHECK_EQ(keep[0], uint8_t{0});
  NC_CHECK_EQ(keep[1], uint8_t{1});
  const E b[] = {{1}};  // the previous batch must not leak into this one
  NC_CHECK_EQ(c.select(b, 1, keep), size_t{1});
  NC_CHECK_EQ(keep[0], uint8_t{1});
  const E d[] = {{0}, {1}, {2}, {0}};
  NC_CHECK_EQ(c.select(d, 4, keep), size_t{3});
  NC_CHECK_EQ(keep[0], uint8_t{0});
  NC_CHECK_EQ(keep[3], uint8_t{1});
  NC_CHECK_EQ(c.select(d, 0, keep), size_t{0});  // an empty batch keeps nothing
}

NC_TEST(conflator_keeps_everything_when_no_instrument_repeats) {
  nc::Conflator c(8);
  const E ev[] = {{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}};
  uint8_t keep[8];
  NC_CHECK_EQ(c.select(ev, 8, keep), size_t{8});
  for (uint8_t k : keep) NC_CHECK_EQ(k, uint8_t{1});
}

namespace {

// Runs a burst through a conflating server and checks everything that must hold however the timing falls.
void conflation_invariants(size_t workers, CacheFormat fmt, size_t batch) {
  const Weights w = make_model(Cfg{}, 31);
  const size_t n_inst = 6;
  const auto stream = make_stream(n_inst, 20000, 13);  // far faster than the workers can step: queues pile up
  ServerConfig cfg;
  cfg.workers = workers;
  cfg.instruments = n_inst;
  cfg.format = fmt;
  cfg.conflation = Conflation::Latest;
  cfg.conflate_batch = batch;
  cfg.record_capacity = stream.size();
  cfg.queue_capacity = 8192;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  feed(srv, stream);
  srv.finish();

  uint64_t processed = 0, dropped = 0;
  std::vector<uint32_t> processed_seq;
  for (size_t k = 0; k < workers; ++k) {
    processed += srv.stats(k).processed;
    dropped += srv.stats(k).dropped;
    NC_CHECK_EQ(srv.stats(k).log.size(), static_cast<size_t>(srv.stats(k).processed));
    uint32_t prev_seq = 0;
    bool first = true;
    for (const Processed& p : srv.stats(k).log) {
      if (!first) NC_CHECK(p.seq > prev_seq);  // within a worker, trades are processed in arrival order
      first = false;
      prev_seq = p.seq;
      processed_seq.push_back(p.seq);
    }
  }
  NC_CHECK_EQ(processed + dropped, static_cast<uint64_t>(stream.size()));  // every trade is processed or counted as dropped
  NC_CHECK(dropped > 0);                                                   // the burst really did pile up
  std::sort(processed_seq.begin(), processed_seq.end());
  NC_CHECK(std::adjacent_find(processed_seq.begin(), processed_seq.end()) == processed_seq.end());  // none twice

  // The newest trade of every instrument is never dropped.
  std::vector<int64_t> newest(n_inst, -1);
  for (size_t i = 0; i < stream.size(); ++i) newest[stream[i].inst] = static_cast<int64_t>(i);
  for (size_t i = 0; i < n_inst; ++i)
    if (newest[i] >= 0) NC_CHECK(std::binary_search(processed_seq.begin(), processed_seq.end(), static_cast<uint32_t>(newest[i])));

  // What was processed, replayed in order through one ordinary engine, gives bit for bit the same last outputs.
  std::vector<Trade> survivors;
  for (uint32_t seq : processed_seq) survivors.push_back(stream[seq]);
  std::vector<std::vector<float>> ref;
  std::vector<size_t> counts;
  sequential(w, n_inst, survivors, fmt, 0, ref, counts);
  for (size_t i = 0; i < n_inst; ++i) {
    float o[2] = {0, 0};
    const bool seen = srv.last_output(static_cast<uint32_t>(i), o);
    NC_CHECK_EQ(seen, counts[i] > 0);
    if (seen) NC_CHECK(std::memcmp(o, ref[i].data(), sizeof o) == 0);
  }
}

}  // namespace

NC_TEST(conflating_server_one_worker_invariants) { conflation_invariants(1, CacheFormat::Fp32, 1024); }
NC_TEST(conflating_server_three_workers_int8_invariants) { conflation_invariants(3, CacheFormat::Int8PerHead, 1024); }
NC_TEST(conflating_server_small_batches_invariants) { conflation_invariants(2, CacheFormat::Fp32, 4); }

NC_TEST(without_conflation_nothing_is_dropped_and_everything_is_logged) {
  const Weights w = make_model(Cfg{}, 32);
  const auto stream = make_stream(5, 3000, 14);
  ServerConfig cfg;
  cfg.workers = 2;
  cfg.instruments = 5;
  cfg.record_capacity = stream.size();
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  feed(srv, stream);
  srv.finish();
  NC_CHECK_EQ(srv.stats(0).dropped + srv.stats(1).dropped, uint64_t{0});
  NC_CHECK_EQ(srv.stats(0).log.size() + srv.stats(1).log.size(), stream.size());
}

NC_TEST(an_idle_conflating_server_processes_every_trade) {
  // Trades arrive one at a time with the worker keeping up (we wait until each is handled): conflation must drop nothing.
  const Weights w = make_model(Cfg{}, 33);
  ServerConfig cfg;
  cfg.workers = 1;
  cfg.instruments = 2;
  cfg.conflation = Conflation::Latest;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  const auto stream = make_stream(2, 60, 15);
  for (size_t i = 0; i < stream.size(); ++i) {
    const TradeEvent ev{stream[i].inst, stream[i].tok, static_cast<uint32_t>(i), 1};
    while (!srv.submit(ev)) {
    }
    // wait until the worker has dealt with it, so the next trade never finds another one waiting (bounded, never hangs)
    const uint64_t t0 = Clock::global().now_ns();
    while (srv.handled(0) < i + 1 && Clock::global().now_ns() - t0 < 5000000000ull) std::this_thread::yield();
    NC_CHECK_EQ(srv.handled(0), static_cast<uint64_t>(i + 1));
  }
  srv.finish();
  NC_CHECK_EQ(srv.stats(0).dropped, uint64_t{0});
  NC_CHECK_EQ(srv.stats(0).processed, uint64_t{60});
}

NC_TEST(a_flood_of_one_instrument_is_mostly_conflated) {
  // 30000 trades of one instrument arrive about 100 times faster than they can be stepped: each time the worker comes
  // back to the queue it should find a pile of them and keep only the newest. A policy that dropped just one trade per
  // batch (or none) would process nearly everything.
  const Weights w = make_model(Cfg{}, 34);
  ServerConfig cfg;
  cfg.workers = 1;
  cfg.instruments = 1;
  cfg.conflation = Conflation::Latest;
  cfg.queue_capacity = 8192;
  cfg.record_capacity = 30000;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  const auto stream = make_stream(1, 30000, 16);
  feed(srv, stream);
  srv.finish();
  const WorkerStats& st = srv.stats(0);
  NC_CHECK_EQ(st.processed + st.dropped, uint64_t{30000});
  NC_CHECK(st.processed >= 1);
  NC_CHECK(st.processed * 2 < 30000);  // far fewer than half were processed
  NC_CHECK_EQ(st.log.back().seq, uint32_t{29999});  // the very last trade is processed
}

NC_TEST(logged_finish_times_are_real_and_never_go_backwards) {
  const Weights w = make_model(Cfg{}, 35);
  ServerConfig cfg;
  cfg.workers = 2;
  cfg.instruments = 4;
  cfg.record_capacity = 2000;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  const uint64_t before = Clock::global().now_ns();
  const auto stream = make_stream(4, 2000, 17);
  feed(srv, stream);
  srv.finish();
  const uint64_t after = Clock::global().now_ns();
  for (size_t k = 0; k < 2; ++k) {
    uint64_t prev = before;
    for (const Processed& p : srv.stats(k).log) {
      NC_CHECK(p.done_ns >= prev);
      NC_CHECK(p.done_ns <= after);
      prev = p.done_ns;
    }
  }
}

// ---- metrics stream ----

namespace {
std::vector<MetricSample> drain_all(ShardServer& srv, size_t worker) {
  std::vector<MetricSample> v;
  MetricSample m;
  while (srv.poll_metrics(worker, m)) v.push_back(m);
  return v;
}
}  // namespace

NC_TEST(metric_samples_add_up_to_what_the_worker_did) {
  const Weights w = make_model(Cfg{}, 36);
  ServerConfig cfg;
  cfg.workers = 2;
  cfg.instruments = 4;
  cfg.metrics_every = 100;
  cfg.metrics_capacity = 4096;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  const auto stream = make_stream(4, 5030, 18);
  feed(srv, stream);
  srv.finish();
  size_t total = 0;
  for (size_t k = 0; k < 2; ++k) {
    const auto v = drain_all(srv, k);
    const uint64_t n = srv.stats(k).processed;
    NC_CHECK_EQ(srv.metrics_lost(k), 0u);
    NC_CHECK_EQ(v.size(), (n + 99) / 100);  // a full window every 100 trades plus the shorter last one
    uint64_t window_sum = 0, prev_handled = 0, prev_t = 0;
    for (const MetricSample& m : v) {
      NC_CHECK_EQ(m.worker, static_cast<uint32_t>(k));
      NC_CHECK(m.handled > prev_handled && m.t_ns >= prev_t);
      NC_CHECK_EQ(m.window_trades, m.handled - prev_handled);
      NC_CHECK(m.step_p50 > 0 && m.step_p50 <= m.step_p99 && m.step_p99 <= m.step_max);
      NC_CHECK(m.e2e_p50 <= m.e2e_p99 && m.e2e_p99 <= m.e2e_max);
      window_sum += m.window_trades;
      prev_handled = m.handled, prev_t = m.t_ns;
    }
    NC_CHECK_EQ(window_sum, n);
    NC_CHECK_EQ(v.back().processed, n);
    total += n;
  }
  NC_CHECK_EQ(total, stream.size());
}

NC_TEST(a_full_metrics_ring_loses_samples_and_never_blocks_the_worker) {
  const Weights w = make_model(Cfg{}, 37);
  ServerConfig cfg;
  cfg.workers = 1;
  cfg.instruments = 2;
  cfg.metrics_every = 10;
  cfg.metrics_capacity = 8;  // nobody reads, so it fills after 8 samples
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  const auto stream = make_stream(2, 3000, 19);
  feed(srv, stream);
  srv.finish();  // would hang here if a full ring made the worker wait
  NC_CHECK_EQ(srv.stats(0).processed, stream.size());
  const auto v = drain_all(srv, 0);
  NC_CHECK(v.size() <= 8 && v.size() >= 7);  // the ring keeps one slot free
  NC_CHECK_EQ(v.size() + srv.metrics_lost(0), 300u);
  NC_CHECK(srv.metrics_lost(0) > 250);
}

NC_TEST(metrics_are_off_by_default_and_need_the_timers) {
  const Weights w = make_model(Cfg{}, 38);
  for (int mode = 0; mode < 2; ++mode) {
    ServerConfig cfg;
    cfg.workers = 1;
    cfg.instruments = 2;
    if (mode == 0) cfg.metrics_every = 0;                       // not asked for
    else cfg.metrics_every = 10, cfg.measure = false;           // asked for, but nothing is timed
    ShardServer srv;
    std::string err;
    NC_CHECK(srv.start(w, cfg, &err));
    feed(srv, make_stream(2, 500, 20));
    srv.finish();
    NC_CHECK_EQ(drain_all(srv, 0).size(), 0u);
    NC_CHECK_EQ(srv.metrics_lost(0), 0u);
  }
}

NC_TEST(the_json_line_has_every_field_and_the_run_label) {
  MetricSample m;
  m.worker = 3, m.queue_depth = 7, m.t_ns = 1500000, m.handled = 100, m.processed = 90, m.dropped = 10, m.window_trades = 40;
  m.step_p50 = 11, m.step_p99 = 22, m.step_max = 33, m.e2e_p50 = 44, m.e2e_p99 = 55, m.e2e_max = 66, m.lost = 2;
  const std::string plain = metric_json(m);
  NC_CHECK_EQ(plain,
              std::string("{\"worker\":3,\"t_ms\":1.500,\"queue\":7,\"handled\":100,\"processed\":90,\"dropped\":10,\"window\":40,"
                          "\"step_p50\":11,\"step_p99\":22,\"step_max\":33,\"e2e_p50\":44,\"e2e_p99\":55,\"e2e_max\":66,\"lost\":2}"));
  const std::string tagged = metric_json(m, "load0.8-on");
  NC_CHECK(tagged.rfind("{\"run\":\"load0.8-on\",\"worker\":3,", 0) == 0);
}

NC_TEST(the_writer_puts_one_line_per_sample_in_a_file) {
  const Weights w = make_model(Cfg{}, 39);
  ServerConfig cfg;
  cfg.workers = 2;
  cfg.instruments = 4;
  cfg.metrics_every = 50;
  cfg.metrics_capacity = 4096;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  MetricsWriter<ShardServer> writer;
  const std::string path = "metrics_writer_test.jsonl";
  NC_CHECK(writer.start(srv, path, "t"));
  feed(srv, make_stream(4, 2000, 21));
  srv.finish();
  writer.stop();
  size_t want = 0;
  for (size_t k = 0; k < 2; ++k) want += (srv.stats(k).processed + 49) / 50;
  NC_CHECK_EQ(writer.lines(), static_cast<uint64_t>(want));
  std::FILE* f = std::fopen(path.c_str(), "rb");
  NC_CHECK(f != nullptr);
  size_t lines = 0;
  char buf[1024];
  while (std::fgets(buf, sizeof buf, f)) {
    const std::string l = buf;
    NC_CHECK(l.rfind("{\"run\":\"t\",\"worker\":", 0) == 0 && l.size() > 2 && l[l.size() - 2] == '}');
    ++lines;
  }
  std::fclose(f);
  std::remove(path.c_str());
  NC_CHECK_EQ(lines, want);
  MetricsWriter<ShardServer> bad;
  NC_CHECK(!bad.start(srv, "/nonexistent-dir/x.jsonl"));
}

NC_TEST(metric_windows_start_afresh_and_measure_the_right_things) {
  const Weights w = make_model(Cfg{}, 40);
  ServerConfig cfg;
  cfg.workers = 1;
  cfg.instruments = 4;
  cfg.metrics_every = 40;
  cfg.metrics_capacity = 4096;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  // Every trade is "due" at the start, so the time from due to answer keeps growing through the run.
  const uint64_t start = Clock::global().now_ns();
  uint32_t seq = 0;
  for (const Trade& x : make_stream(4, 4000, 22)) {
    const TradeEvent ev{x.inst, x.tok, seq++, start};
    while (!srv.submit(ev)) {
    }
  }
  srv.finish();
  const auto v = drain_all(srv, 0);
  NC_CHECK_EQ(v.size(), 100u);
  bool max_ever_fell = false;
  for (size_t i = 0; i < v.size(); ++i) {
    NC_CHECK(v[i].e2e_p50 > v[i].step_max);  // the time since due includes far more than the step itself
    if (i && v[i].step_max < v[i - 1].step_max) max_ever_fell = true;
    // Every trade of a window is answered after every trade of the previous one, so its time-since-due is larger than
    // anything in the previous window (10% slack for the histogram's bucket width). A window that kept the earlier ones
    // would have a median far below the latest maximum.
    if (i >= 10) NC_CHECK(v[i].e2e_p50 * 1.1 >= static_cast<double>(v[i - 1].e2e_max));
  }
  // A window that was not emptied would show a step maximum that can only grow. With real timing noise over 100 windows it falls.
  NC_CHECK(max_ever_fell);
}

NC_TEST(metric_samples_count_trades_dropped_by_conflation) {
  const Weights w = make_model(Cfg{}, 41);
  ServerConfig cfg;
  cfg.workers = 1;
  cfg.instruments = 1;
  cfg.conflation = Conflation::Latest;
  cfg.queue_capacity = 8192;
  cfg.metrics_every = 500;
  cfg.metrics_capacity = 4096;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  feed(srv, make_stream(1, 30000, 23));
  srv.finish();
  const auto v = drain_all(srv, 0);
  NC_CHECK(!v.empty());
  for (const MetricSample& m : v) NC_CHECK_EQ(m.processed + m.dropped, m.handled);
  NC_CHECK_EQ(v.back().handled, uint64_t{30000});
  NC_CHECK_EQ(v.back().dropped, srv.stats(0).dropped);
  NC_CHECK_EQ(v.back().processed, srv.stats(0).processed);
  NC_CHECK(v.back().dropped > 0 && v.back().processed < v.back().handled);
}

NC_TEST(each_worker_has_its_own_ring_and_its_own_lost_count) {
  const Weights w = make_model(Cfg{}, 42);
  ServerConfig cfg;
  cfg.workers = 2;
  cfg.instruments = 2;
  cfg.assignment = Assignment::RoundRobin;  // instrument 0 -> worker 0, instrument 1 -> worker 1
  cfg.metrics_every = 10;
  cfg.metrics_capacity = 8;
  ShardServer srv;
  std::string err;
  NC_CHECK(srv.start(w, cfg, &err));
  std::vector<Trade> s;
  for (const Trade& t : make_stream(2, 2000, 24)) s.push_back({t.inst, t.tok});
  for (size_t i = 0; i < 30; ++i) s[i].inst = 0;       // worker 0 gets 3 samples' worth...
  for (size_t i = 30; i < s.size(); ++i) s[i].inst = 1;  // ...worker 1 gets the rest and overflows its ring
  feed(srv, s);
  srv.finish();
  NC_CHECK_EQ(srv.metrics_lost(0), 0u);
  NC_CHECK(srv.metrics_lost(1) > 100);
  NC_CHECK_EQ(drain_all(srv, 0).size(), 3u);
  for (const MetricSample& m : drain_all(srv, 1)) NC_CHECK_EQ(m.worker, 1u);
}
