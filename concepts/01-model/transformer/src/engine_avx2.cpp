// AVX2 + FMA implementation. Compiled with -mavx2 -mfma; only called after avx2_available() said yes.
//
// Layout choices:
//  * Weight matrices are stored transposed ([in][out]). A matrix-vector product then broadcasts one input value
//    and does a fused multiply-add across 8 outputs at a time, with the accumulators kept in registers. No
//    horizontal sums are needed.
//  * Keys are stored transposed per head ([head, dim][position]) so the scores for 8 positions come from one
//    broadcast query value and 8 consecutive key values.
#include <immintrin.h>

#include <cmath>
#include <cstring>

#include "engine_impl.hpp"

namespace nc::detail {

namespace {

inline float hsum(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  return _mm_cvtss_f32(lo);
}

inline float hmax(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_max_ps(lo, hi);
  lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
  return _mm_cvtss_f32(lo);
}

// exp(x) for 8 floats, relative error about 1e-7 on the clamped range [-87.3, 88.4]. (Cephes polynomial.)
inline __m256 exp256(__m256 x) {
  x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
  x = _mm256_max_ps(x, _mm256_set1_ps(-87.3365447f));
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  const __m256 z = _mm256_mul_ps(x, x);
  __m256 y = _mm256_set1_ps(1.9875691500E-4f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
  y = _mm256_fmadd_ps(y, z, x);
  y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
  __m256i n = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
  n = _mm256_slli_epi32(n, 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(n));
}

// GELU, tanh form: 0.5 x (1 + tanh(z)) = x / (1 + exp(-2 z)), z = sqrt(2/pi) (x + 0.044715 x^3)
inline __m256 gelu256(__m256 x) {
  const __m256 x2 = _mm256_mul_ps(x, x);
  const __m256 inner = _mm256_mul_ps(x, _mm256_fmadd_ps(_mm256_set1_ps(0.044715f), x2, _mm256_set1_ps(1.0f)));
  const __m256 e = exp256(_mm256_mul_ps(inner, _mm256_set1_ps(-2.0f * 0.7978845608028654f)));
  return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

// y[0..out) = b + x[0..in) * Wt   (Wt is [in][out]); NB vectors of 8 outputs from column block `oc`.
template <int NB>
inline void lin_block(const float* x, const float* Wt, const float* b, float* y, int in, int out, int oc) {
  __m256 acc[NB];
  for (int k = 0; k < NB; ++k) acc[k] = _mm256_loadu_ps(b + oc + 8 * k);
  for (int i = 0; i < in; ++i) {
    const __m256 xb = _mm256_set1_ps(x[i]);
    const float* w = Wt + static_cast<size_t>(i) * out + oc;
    for (int k = 0; k < NB; ++k) acc[k] = _mm256_fmadd_ps(xb, _mm256_loadu_ps(w + 8 * k), acc[k]);
  }
  for (int k = 0; k < NB; ++k) _mm256_storeu_ps(y + oc + 8 * k, acc[k]);
}

void linear(const float* x, const float* Wt, const float* b, float* y, int in, int out) {
  int oc = 0;
  for (; oc + 64 <= out; oc += 64) lin_block<8>(x, Wt, b, y, in, out, oc);
  switch ((out - oc) / 8) {
    case 7: lin_block<7>(x, Wt, b, y, in, out, oc); break;
    case 6: lin_block<6>(x, Wt, b, y, in, out, oc); break;
    case 5: lin_block<5>(x, Wt, b, y, in, out, oc); break;
    case 4: lin_block<4>(x, Wt, b, y, in, out, oc); break;
    case 3: lin_block<3>(x, Wt, b, y, in, out, oc); break;
    case 2: lin_block<2>(x, Wt, b, y, in, out, oc); break;
    case 1: lin_block<1>(x, Wt, b, y, in, out, oc); break;
    default: break;
  }
}

void layer_norm(const float* x, const float* g, const float* b, int d, float* y) {
  __m256 s = _mm256_setzero_ps();
  for (int i = 0; i < d; i += 8) s = _mm256_add_ps(s, _mm256_loadu_ps(x + i));
  const float mean = hsum(s) / static_cast<float>(d);
  const __m256 mv = _mm256_set1_ps(mean);
  __m256 vs = _mm256_setzero_ps();
  for (int i = 0; i < d; i += 8) {
    const __m256 t = _mm256_sub_ps(_mm256_loadu_ps(x + i), mv);
    vs = _mm256_fmadd_ps(t, t, vs);
  }
  const float rstd = 1.0f / std::sqrt(hsum(vs) / static_cast<float>(d) + 1e-5f);
  const __m256 rv = _mm256_set1_ps(rstd);
  for (int i = 0; i < d; i += 8) {
    const __m256 t = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), mv), rv);
    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(t, _mm256_loadu_ps(g + i), _mm256_loadu_ps(b + i)));
  }
}

// Where one position's keys and values live. Keys are stored transposed ([head, dim][slot]); values row by row.
// With cap == SIZE_MAX every position has its own slot (full-sequence mode); with a finite cap (a multiple of 8)
// position p lives in slot p % cap, so only the last `cap` positions are kept (streaming mode).
struct KvView {
  const float* q;   // this position's query, d floats
  const float* kt;  // [d][kstride]
  size_t kstride;
  const float* v;   // [slot][d]
  size_t cap;
  // int8 storage (used when Q8 is true): same layout with int8 values, plus one float scale per group of gs values
  const int8_t* kt8 = nullptr;
  const float* kscale = nullptr;  // [ng][cap]
  const int8_t* v8 = nullptr;
  const float* vscale = nullptr;  // [cap][ng]
  size_t gs = 0, ng = 0;
};

// Attention for one position i and one head: writes hd values to `o`. The order of every floating-point
// operation depends only on the absolute positions, never on where they are stored, so the two modes agree bit for bit.
template <bool Q8>
void attend(const Model& m, float* sb, const KvView& kv, size_t i, int head, float* o) {
  const Config& c = m.cfg;
  const int d = c.d, hd = c.hd;
  const size_t jlo = i + 1 > static_cast<size_t>(c.window) ? i + 1 - c.window : 0;
  const size_t c0 = jlo & ~static_cast<size_t>(7);
  const float* q = kv.q + head * hd;
  const size_t grp = Q8 ? static_cast<size_t>(head) * hd / kv.gs : 0;  // which scale group this head belongs to
  const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt(static_cast<float>(hd)));
  const __m256 slope = _mm256_set1_ps(m.slopes[head]);
  const __m256 iota = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
  const __m256i iota_i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  const __m256 ninf = _mm256_set1_ps(-INFINITY);
  __m256 mx = ninf;
  size_t slot = c0 % kv.cap;  // chunks start on multiples of 8 and cap is a multiple of 8, so a chunk never wraps
  for (size_t cc = c0; cc <= i; cc += 8) {
    __m256 acc = _mm256_setzero_ps();
    if constexpr (Q8) {
      for (int e = 0; e < hd; ++e) {
        const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&kv.kt8[static_cast<size_t>(head * hd + e) * kv.kstride + slot]));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(q[e]), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8)), acc);
      }
      acc = _mm256_mul_ps(acc, _mm256_loadu_ps(&kv.kscale[grp * kv.kstride + slot]));
    } else {
      for (int e = 0; e < hd; ++e)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(q[e]), _mm256_loadu_ps(&kv.kt[static_cast<size_t>(head * hd + e) * kv.kstride + slot]), acc);
    }
    const __m256 dist = _mm256_sub_ps(_mm256_set1_ps(static_cast<float>(i - cc)), iota);
    const __m256 sc = _mm256_fnmadd_ps(slope, dist, _mm256_mul_ps(acc, scale));
    const __m256i jv = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(cc)), iota_i);
    const __m256i ok = _mm256_and_si256(_mm256_cmpgt_epi32(jv, _mm256_set1_epi32(static_cast<int>(jlo) - 1)),
                                        _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(i) + 1), jv));
    const __m256 masked = _mm256_blendv_ps(ninf, sc, _mm256_castsi256_ps(ok));
    _mm256_storeu_ps(sb + (cc - c0), masked);
    mx = _mm256_max_ps(mx, masked);
    slot += 8;
    if (slot >= kv.cap) slot -= kv.cap;
  }
  const __m256 mv = _mm256_set1_ps(hmax(mx));
  __m256 sum = _mm256_setzero_ps();
  for (size_t cc = c0; cc <= i; cc += 8) {
    const __m256 sv = _mm256_loadu_ps(sb + (cc - c0));
    __m256 e = exp256(_mm256_sub_ps(sv, mv));
    e = _mm256_and_ps(e, _mm256_cmp_ps(sv, ninf, _CMP_GT_OQ));  // masked lanes contribute exactly zero
    _mm256_storeu_ps(sb + (cc - c0), e);
    sum = _mm256_add_ps(sum, e);
  }
  const float inv = 1.0f / hsum(sum);
  __m256 acc[4];
  const int nv = hd / 8;
  for (int k = 0; k < nv; ++k) acc[k] = _mm256_setzero_ps();
  size_t vslot = jlo % kv.cap;
  for (size_t j = jlo; j <= i; ++j) {
    if constexpr (Q8) {
      const __m256 p = _mm256_set1_ps(sb[j - c0] * kv.vscale[vslot * kv.ng + grp]);
      const int8_t* vr = &kv.v8[vslot * d + head * hd];
      for (int k = 0; k < nv; ++k)
        acc[k] = _mm256_fmadd_ps(p, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(vr + 8 * k)))), acc[k]);
    } else {
      const __m256 p = _mm256_set1_ps(sb[j - c0]);
      const float* vr = &kv.v[vslot * d + head * hd];
      for (int k = 0; k < nv; ++k) acc[k] = _mm256_fmadd_ps(p, _mm256_loadu_ps(vr + 8 * k), acc[k]);
    }
    if (++vslot == kv.cap) vslot = 0;
  }
  const __m256 iv = _mm256_set1_ps(inv);
  for (int k = 0; k < nv; ++k) _mm256_storeu_ps(o + 8 * k, _mm256_mul_ps(acc[k], iv));
}

// x (one row, d floats) += proj(att); then x += mlp(ln2(x)). Shared by both modes.
void block_tail(const Model& m, const LayerF& p, Scratch& s, float* x) {
  const Config& c = m.cfg;
  const int d = c.d;
  float* h = s.hbuf.data();
  linear(s.att.data(), p.wproj.data(), p.bproj.data(), h, d, d);
  for (int e = 0; e < d; e += 8) _mm256_storeu_ps(x + e, _mm256_add_ps(_mm256_loadu_ps(x + e), _mm256_loadu_ps(h + e)));
  layer_norm(x, p.ln2_g.data(), p.ln2_b.data(), d, h);
  linear(h, p.w1.data(), p.b1.data(), s.fbuf.data(), d, c.ff);
  for (int e = 0; e < c.ff; e += 8) _mm256_storeu_ps(&s.fbuf[e], gelu256(_mm256_loadu_ps(&s.fbuf[e])));
  linear(s.fbuf.data(), p.w2.data(), p.b2.data(), h, c.ff, d);
  for (int e = 0; e < d; e += 8) _mm256_storeu_ps(x + e, _mm256_add_ps(_mm256_loadu_ps(x + e), _mm256_loadu_ps(h + e)));
}

void embed(const Model& m, const Token& t, float* x) {
  const int d = m.cfg.d;
  const float* e0 = &m.emb[0][static_cast<size_t>(t.price) * d];
  const float* e1 = &m.emb[1][static_cast<size_t>(t.size) * d];
  const float* e2 = &m.emb[2][static_cast<size_t>(t.dt) * d];
  const float* e3 = &m.emb[3][static_cast<size_t>(t.side) * d];
  for (int e = 0; e < d; e += 8) {
    __m256 v = _mm256_add_ps(_mm256_loadu_ps(e0 + e), _mm256_loadu_ps(e1 + e));
    v = _mm256_add_ps(v, _mm256_loadu_ps(e2 + e));
    v = _mm256_add_ps(v, _mm256_loadu_ps(e3 + e));
    _mm256_storeu_ps(x + e, v);
  }
}

void head_out(const Model& m, Scratch& s, const float* x, float* out) {
  const Config& c = m.cfg;
  const int d = c.d;
  float* h = s.hbuf.data();
  layer_norm(x, m.lnf_g.data(), m.lnf_b.data(), d, h);
  for (int k = 0; k < c.targets; ++k) {
    __m256 acc = _mm256_setzero_ps();
    for (int e = 0; e < d; e += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(h + e), _mm256_loadu_ps(&m.head_w[static_cast<size_t>(k) * d + e]), acc);
    out[k] = hsum(acc) + m.head_b[k];
  }
}

}  // namespace

void quantize_group_avx2(const float* x, int n, int8_t* q, float* scale) {
  const __m256 sign = _mm256_set1_ps(-0.0f);
  __m256 mx = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 8) mx = _mm256_max_ps(mx, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)));
  const float m = hmax(mx);
  if (m == 0.0f) {
    *scale = 0.0f;
    std::memset(q, 0, static_cast<size_t>(n));
    return;
  }
  *scale = m / 127.0f;
  const __m256 inv = _mm256_set1_ps(127.0f / m);
  const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
  alignas(32) int32_t t[8];
  for (int i = 0; i < n; i += 8) {
    __m256i r = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), inv));  // nearest, ties to even
    r = _mm256_min_epi32(_mm256_max_epi32(r, lo), hi);
    _mm256_store_si256(reinterpret_cast<__m256i*>(t), r);
    for (int k = 0; k < 8; ++k) q[i + k] = static_cast<int8_t>(t[k]);
  }
}

float exp_avx2(float x) {
  float o[8];
  _mm256_storeu_ps(o, exp256(_mm256_set1_ps(x)));
  return o[0];
}

float gelu_avx2(float x) {
  float o[8];
  _mm256_storeu_ps(o, gelu256(_mm256_set1_ps(x)));
  return o[0];
}

void forward_avx2(const Model& m, Scratch& s, const Token* t, size_t L, size_t first_out, float* out) {
  const Config& c = m.cfg;
  const int d = c.d;
  float* x = s.x.data();
  for (size_t i = 0; i < L; ++i) embed(m, t[i], x + i * d);
  float* h = s.hbuf.data();
  float* qkv = s.tmp.data();
  for (int l = 0; l < c.layers; ++l) {
    const LayerF& p = m.lf[l];
    // 1. queries, keys and values for every position (keys go into the transposed store)
    for (size_t i = 0; i < L; ++i) {
      layer_norm(x + i * d, p.ln1_g.data(), p.ln1_b.data(), d, h);
      linear(h, p.wqkv.data(), p.bqkv.data(), qkv, d, 3 * d);
      std::memcpy(&s.q[i * d], qkv, sizeof(float) * d);
      std::memcpy(&s.v[i * d], qkv + 2 * d, sizeof(float) * d);
      for (int e = 0; e < d; ++e) s.kt[static_cast<size_t>(e) * s.lpad + i] = qkv[d + e];
    }
    // 2. attention, projection and feed-forward. The last layer only needs the positions that will be read out.
    const size_t from = (l == c.layers - 1) ? first_out : 0;
    for (size_t i = from; i < L; ++i) {
      const KvView kv{&s.q[i * d], s.kt.data(), s.lpad, s.v.data(), SIZE_MAX};
      for (int hh = 0; hh < c.heads; ++hh) attend<false>(m, s.sbuf.data(), kv, i, hh, s.att.data() + hh * c.hd);
      block_tail(m, p, s, x + i * d);
    }
  }
  for (size_t i = first_out; i < L; ++i) head_out(m, s, x + i * d, out + (i - first_out) * c.targets);
}

// One new token, using the cached keys and values of the earlier ones.
void step_avx2(const Model& m, Scratch& s, KvData& kvd, const Token& tok, float* out) {
  const Config& c = m.cfg;
  const int d = c.d;
  const size_t i = kvd.n;
  const size_t slot = i % kvd.cap;
  const bool q8 = kvd.fmt != CacheFormat::Fp32;
  float* x = s.x.data();
  embed(m, tok, x);
  float* h = s.hbuf.data();
  float* qkv = s.tmp.data();
  for (int l = 0; l < c.layers; ++l) {
    const LayerF& p = m.lf[l];
    layer_norm(x, p.ln1_g.data(), p.ln1_b.data(), d, h);
    linear(h, p.wqkv.data(), p.bqkv.data(), qkv, d, 3 * d);
    if (!q8) {
      float* kt = kvd.kt.data() + static_cast<size_t>(l) * d * kvd.cap;
      float* v = kvd.v.data() + static_cast<size_t>(l) * kvd.cap * d;
      std::memcpy(&v[slot * d], qkv + 2 * d, sizeof(float) * d);
      for (int e = 0; e < d; ++e) kt[static_cast<size_t>(e) * kvd.cap + slot] = qkv[d + e];
      const KvView kv{qkv, kt, kvd.cap, v, kvd.cap};
      for (int hh = 0; hh < c.heads; ++hh) attend<false>(m, s.sbuf.data(), kv, i, hh, s.att.data() + hh * c.hd);
    } else {
      int8_t* kt8 = kvd.kt8.data() + static_cast<size_t>(l) * d * kvd.cap;
      int8_t* v8 = kvd.v8.data() + static_cast<size_t>(l) * kvd.cap * d;
      float* ks = kvd.ks.data() + static_cast<size_t>(l) * kvd.ng * kvd.cap;
      float* vs = kvd.vs.data() + static_cast<size_t>(l) * kvd.cap * kvd.ng;
      int8_t qk[512];  // init() limits d to 512
      for (size_t g = 0; g < kvd.ng; ++g) {
        quantize_group_avx2(qkv + d + g * kvd.gs, static_cast<int>(kvd.gs), qk, &ks[g * kvd.cap + slot]);
        for (size_t e = 0; e < kvd.gs; ++e) kt8[(g * kvd.gs + e) * kvd.cap + slot] = qk[e];
        quantize_group_avx2(qkv + 2 * d + g * kvd.gs, static_cast<int>(kvd.gs), &v8[slot * d + g * kvd.gs], &vs[slot * kvd.ng + g]);
      }
      KvView kv{qkv, nullptr, kvd.cap, nullptr, kvd.cap};
      kv.kt8 = kt8, kv.kscale = ks, kv.v8 = v8, kv.vscale = vs, kv.gs = kvd.gs, kv.ng = kvd.ng;
      for (int hh = 0; hh < c.heads; ++hh) attend<true>(m, s.sbuf.data(), kv, i, hh, s.att.data() + hh * c.hd);
    }
    block_tail(m, p, s, x);
  }
  head_out(m, s, x, out);
  kvd.n = i + 1;
}

}  // namespace nc::detail
