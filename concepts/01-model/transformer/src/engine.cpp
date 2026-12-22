#include "nc/engine.hpp"

#include <algorithm>
#include <cmath>

#include "engine_impl.hpp"

namespace nc {

namespace {
std::vector<double> to_d(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }
std::vector<float> transpose(const std::vector<float>& w, size_t out, size_t in) {  // [out][in] -> [in][out]
  std::vector<float> t(w.size());
  for (size_t o = 0; o < out; ++o)
    for (size_t i = 0; i < in; ++i) t[i * out + o] = w[o * in + i];
  return t;
}
void set_err(std::string* e, const std::string& m) {
  if (e) *e = m;
}
}  // namespace

bool avx2_available() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

struct Engine::State {
  detail::Model m;
  detail::Scratch sc;
  size_t max_len = 0;
  std::vector<double> mean, stdev;
};

Engine::Engine() = default;
Engine::~Engine() = default;

bool Engine::init(const Weights& w, size_t max_len, std::string* err) {
  if (w.model_type != kTransformer) return set_err(err, "not a transformer file"), false;
  if (!check_shapes(w, err)) return false;
  if (max_len == 0 || max_len > 1u << 16) return set_err(err, "bad max_len"), false;
  const int d = static_cast<int>(w.d_model), heads = static_cast<int>(w.n_heads);
  const int hd = d / heads, ff = static_cast<int>(w.d_ff);
  if (d > 512) return set_err(err, "d must be at most 512"), false;
  if (d % 8 || ff % 8 || hd % 8 || hd > 32) return set_err(err, "d, ff and head size must be multiples of 8 (head size at most 32)"), false;
  auto s = std::make_unique<State>();
  detail::Config& c = s->m.cfg;
  c.d = d, c.layers = static_cast<int>(w.n_layers), c.heads = heads, c.ff = ff, c.window = static_cast<int>(w.window);
  c.hd = hd, c.targets = static_cast<int>(w.y_mean.size());
  for (int i = 0; i < 4; ++i) c.vocab[i] = static_cast<int>(w.vocab[i]);
  auto T = [&](const std::string& n) -> const std::vector<float>& { return w.tensors.at(n).data; };
  const char* en[4] = {"embed.emb_price.weight", "embed.emb_size.weight", "embed.emb_dt.weight", "embed.emb_side.weight"};
  for (int i = 0; i < 4; ++i) s->m.emb[i] = T(en[i]), s->m.embd[i] = to_d(T(en[i]));
  for (int l = 0; l < c.layers; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    detail::LayerF f;
    detail::LayerD g;
    f.ln1_g = T(p + "ln1.weight"), f.ln1_b = T(p + "ln1.bias"), f.ln2_g = T(p + "ln2.weight"), f.ln2_b = T(p + "ln2.bias");
    f.bqkv = T(p + "qkv.bias"), f.bproj = T(p + "proj.bias"), f.b1 = T(p + "fc1.bias"), f.b2 = T(p + "fc2.bias");
    f.wqkv = transpose(T(p + "qkv.weight"), 3 * d, d);
    f.wproj = transpose(T(p + "proj.weight"), d, d);
    f.w1 = transpose(T(p + "fc1.weight"), ff, d);
    f.w2 = transpose(T(p + "fc2.weight"), d, ff);
    g.ln1_g = to_d(f.ln1_g), g.ln1_b = to_d(f.ln1_b), g.ln2_g = to_d(f.ln2_g), g.ln2_b = to_d(f.ln2_b);
    g.bqkv = to_d(f.bqkv), g.bproj = to_d(f.bproj), g.b1 = to_d(f.b1), g.b2 = to_d(f.b2);
    g.wqkv = to_d(T(p + "qkv.weight")), g.wproj = to_d(T(p + "proj.weight"));
    g.w1 = to_d(T(p + "fc1.weight")), g.w2 = to_d(T(p + "fc2.weight"));
    s->m.lf.push_back(std::move(f));
    s->m.ld.push_back(std::move(g));
  }
  s->m.lnf_g = T("ln_f.weight"), s->m.lnf_b = T("ln_f.bias"), s->m.head_w = T("head.weight"), s->m.head_b = T("head.bias");
  s->m.lnf_gd = to_d(s->m.lnf_g), s->m.lnf_bd = to_d(s->m.lnf_b), s->m.head_wd = to_d(s->m.head_w), s->m.head_bd = to_d(s->m.head_b);
  for (int h = 0; h < heads; ++h) s->m.slopes.push_back(static_cast<float>(std::pow(2.0, -8.0 * (h + 1) / heads)));

  s->max_len = max_len;
  detail::Scratch& sc = s->sc;
  sc.lpad = (max_len + 7) / 8 * 8 + 8;
  sc.x.assign(max_len * d, 0.f), sc.q.assign(max_len * d, 0.f), sc.v.assign(max_len * d, 0.f);
  sc.kt.assign(static_cast<size_t>(d) * sc.lpad, 0.f);
  sc.att.assign(d, 0.f), sc.hbuf.assign(d, 0.f), sc.fbuf.assign(ff, 0.f), sc.tmp.assign(3 * d, 0.f);
  sc.sbuf.assign(std::max<size_t>(max_len, w.window) + 32, 0.f);
  s->mean.assign(w.y_mean.begin(), w.y_mean.end());
  s->stdev.assign(w.y_std.begin(), w.y_std.end());
  s_ = std::move(s);
  return true;
}

size_t Engine::max_len() const { return s_ ? s_->max_len : 0; }
size_t Engine::n_targets() const { return s_ ? static_cast<size_t>(s_->m.cfg.targets) : 0; }
size_t Engine::window() const { return s_ ? static_cast<size_t>(s_->m.cfg.window) : 0; }

namespace {
bool tokens_ok(const detail::Config& c, const Token* t, size_t L) {
  for (size_t i = 0; i < L; ++i)
    if (t[i].price >= c.vocab[0] || t[i].size >= c.vocab[1] || t[i].dt >= c.vocab[2] || t[i].side >= c.vocab[3]) return false;
  return true;
}
}  // namespace

bool Engine::forward_all(Impl impl, const Token* toks, size_t L, float* out) {
  if (!s_ || L == 0 || L > s_->max_len || !toks || !out || !tokens_ok(s_->m.cfg, toks, L)) return false;
  if (impl == Impl::Avx2) {
    if (!avx2_available()) return false;
    detail::forward_avx2(s_->m, s_->sc, toks, L, 0, out);
    return true;
  }
  std::vector<double> o(L * s_->m.cfg.targets);
  detail::forward_ref(s_->m, toks, L, o.data());
  for (size_t i = 0; i < o.size(); ++i) out[i] = static_cast<float>(o[i]);
  return true;
}

bool Engine::predict_last(Impl impl, const Token* toks, size_t L, float* out) {
  if (!s_ || L == 0 || L > s_->max_len || !toks || !out || !tokens_ok(s_->m.cfg, toks, L)) return false;
  if (impl == Impl::Avx2) {
    if (!avx2_available()) return false;
    detail::forward_avx2(s_->m, s_->sc, toks, L, L - 1, out);
    return true;
  }
  const size_t nt = s_->m.cfg.targets;
  std::vector<double> o(L * nt);
  detail::forward_ref(s_->m, toks, L, o.data());
  for (size_t k = 0; k < nt; ++k) out[k] = static_cast<float>(o[(L - 1) * nt + k]);
  return true;
}

struct KvCache::Data {
  detail::KvData kv;
  const void* owner = nullptr;  // the engine state that made it; a cache from another model is refused
};
KvCache::KvCache() = default;
KvCache::~KvCache() = default;
KvCache::KvCache(KvCache&&) noexcept = default;
KvCache& KvCache::operator=(KvCache&&) noexcept = default;
size_t KvCache::tokens_seen() const { return d_ ? d_->kv.n : 0; }
size_t KvCache::bytes() const {
  if (!d_) return 0;
  const detail::KvData& k = d_->kv;
  return (k.kt.size() + k.v.size() + k.ks.size() + k.vs.size()) * sizeof(float) + k.kt8.size() + k.v8.size();
}
CacheFormat KvCache::format() const { return d_ ? d_->kv.fmt : CacheFormat::Fp32; }
void KvCache::reset() {
  if (d_) d_->kv.n = 0;
}

bool Engine::make_cache(KvCache& cache, CacheFormat fmt) const {
  if (!s_) return false;
  const detail::Config& c = s_->m.cfg;
  auto d = std::make_unique<KvCache::Data>();
  d->kv.cap = (static_cast<size_t>(c.window) + 7) / 8 * 8;
  d->kv.fmt = fmt;
  const size_t per_layer = static_cast<size_t>(c.d) * d->kv.cap;
  if (fmt == CacheFormat::Fp32) {
    d->kv.kt.assign(c.layers * per_layer, 0.f);
    d->kv.v.assign(c.layers * per_layer, 0.f);
  } else {
    d->kv.gs = fmt == CacheFormat::Int8PerHead ? static_cast<size_t>(c.hd) : static_cast<size_t>(c.d);
    d->kv.ng = static_cast<size_t>(c.d) / d->kv.gs;
    d->kv.kt8.assign(c.layers * per_layer, 0);
    d->kv.v8.assign(c.layers * per_layer, 0);
    d->kv.ks.assign(c.layers * d->kv.ng * d->kv.cap, 0.f);
    d->kv.vs.assign(c.layers * d->kv.ng * d->kv.cap, 0.f);
  }
  d->owner = s_.get();
  cache.d_ = std::move(d);
  return true;
}

bool Engine::step(KvCache& cache, const Token& tok, float* out) {
  if (!s_ || !cache.d_ || cache.d_->owner != s_.get() || !out || !avx2_available()) return false;
  if (!tokens_ok(s_->m.cfg, &tok, 1)) return false;
  detail::step_avx2(s_->m, s_->sc, cache.d_->kv, tok, out);
  return true;
}

bool Engine::forward_fake_quant(CacheFormat fmt, const Token* toks, size_t L, float* out) {
  if (!s_ || L == 0 || L > s_->max_len || !toks || !out || !tokens_ok(s_->m.cfg, toks, L)) return false;
  const int gs = fmt == CacheFormat::Fp32 ? 0 : (fmt == CacheFormat::Int8PerHead ? s_->m.cfg.hd : s_->m.cfg.d);
  std::vector<double> o(L * s_->m.cfg.targets);
  detail::forward_ref(s_->m, toks, L, o.data(), gs);
  for (size_t i = 0; i < o.size(); ++i) out[i] = static_cast<float>(o[i]);
  return true;
}

void Engine::to_real(const float* st, double* real) const {
  for (size_t k = 0; k < n_targets(); ++k) real[k] = static_cast<double>(st[k]) * s_->stdev[k] + s_->mean[k];
}

}  // namespace nc
