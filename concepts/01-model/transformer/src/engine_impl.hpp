// Internal: packed model and scratch memory shared by the two implementations.
#pragma once
#include <vector>

#include "nc/engine.hpp"

namespace nc::detail {

struct Config {
  int d = 0, layers = 0, heads = 0, ff = 0, window = 0, hd = 0, targets = 0;
  int kvh = 0, kvd = 0;  // key/value heads and their total width (kvh * hd). kvh == heads is the ordinary model; fewer shares
                         // each key/value head among heads / kvh query heads, and the cache is kvd / d times the size.
  int vocab[4] = {0, 0, 0, 0};
};

struct LayerF {  // float copy, weight matrices stored transposed: [in][out] so a row is contiguous over outputs
  std::vector<float> ln1_g, ln1_b, wqkv, bqkv, wproj, bproj, ln2_g, ln2_b, w1, b1, w2, b2;
};

struct LayerD {  // double copy in the original [out][in] layout, for the reference implementation
  std::vector<double> ln1_g, ln1_b, wqkv, bqkv, wproj, bproj, ln2_g, ln2_b, w1, b1, w2, b2;
};

struct Model {
  Config cfg;
  std::vector<float> emb[4];
  std::vector<double> embd[4];
  std::vector<LayerF> lf;
  std::vector<LayerD> ld;
  std::vector<float> lnf_g, lnf_b, head_w, head_b;     // head_w is [targets][d]
  std::vector<double> lnf_gd, lnf_bd, head_wd, head_bd;
  std::vector<float> slopes;
};

struct Scratch {
  size_t lpad = 0;
  std::vector<float> x, q, kt, v;      // x,q: [L][d]; v: [L][kvd]; kt: [kvd][lpad] (key head g, dim e at row g*hd+e)
  std::vector<float> att, hbuf, fbuf, sbuf, tmp;
};

constexpr size_t kMaxPages = 64;  // most pages one instrument's window may be split into

// Where one layer's keys and values live, as a list of pages (a flat cache is a single page).
// Keys: [kvd][stride] within a page. Values: [slot][kvd]. Int8 adds scales: keys [ng][stride], values [slot][ng].
// (kvd is the key/value width: d for the ordinary model, less with grouped-query attention.)
struct LayerRefs {
  float* k[kMaxPages];
  float* v[kMaxPages];
  int8_t* k8[kMaxPages];
  int8_t* v8[kMaxPages];
  float* ks[kMaxPages];
  float* vs[kMaxPages];
};

// Cached keys and values for one instrument. Layer l's keys are kt[l*kvd*cap ...] stored [kvd][cap] and its values
// v[l*cap*kvd ...] stored [slot][kvd]; position p lives in slot p % cap.
struct KvData {
  size_t n = 0;    // tokens seen so far
  size_t cap = 0;  // slots per layer, a multiple of 8, at least the attention window
  size_t win = 0;  // trades each new trade attends to: the model window, or a smaller cache budget
  CacheFormat fmt = CacheFormat::Fp32;
  size_t gs = 0, ng = 0;  // int8: values sharing one scale, and number of such groups per vector (kvd / gs)
  std::vector<float> kt, v;           // Fp32
  std::vector<int8_t> kt8, v8;        // Int8: keys [layer][kvd][cap], values [layer][cap][kvd]
  std::vector<float> ks, vs;          // Int8 scales: keys [layer][ng][cap], values [layer][cap][ng]

  // What the step code needs to know about any cache layout (see PagedData for the other one).
  size_t pslots() const { return cap; }   // slots per page: the whole ring is one page
  size_t npages() const { return 1; }
  void refs(int layer, int kvd, LayerRefs& r);
};

// The same thing split into pages from a PagePool. Page p of layer l starts at pool.data(table[p]) + l * layer_bytes.
// Inside a layer block: fp32 = keys [kvd][P], values [P][kvd]; int8 = key scales [ng][P], value scales [P][ng],
// keys [kvd][P] int8, values [P][kvd] int8.
struct PagedData {
  size_t n = 0;       // tokens seen
  size_t cap = 0;     // slots in the ring: window rounded up to a multiple of the page size
  size_t win = 0;     // trades each new trade attends to: the model window, or a smaller cache budget
  size_t P = 0;       // slots per page
  size_t np = 0;      // pages in the ring (cap / P)
  CacheFormat fmt = CacheFormat::Fp32;
  size_t gs = 0, ng = 0;
  size_t layer_bytes = 0;
  PagePool* pool = nullptr;
  std::vector<uint32_t> table;  // page id per ring page, PagePool::kNone if not held
  size_t held = 0, refused = 0, resets = 0;
  size_t reserved = 0;  // pages promised to this cache by the pool and not yet taken
  MemoryPolicy policy = MemoryPolicy::ResetOnRefusal;

  size_t pslots() const { return P; }
  size_t npages() const { return np; }
  void refs(int layer, int kvd, LayerRefs& r);
};

// Bytes of one layer's block inside a page (kvd: key/value width).
size_t layer_block_bytes(CacheFormat fmt, int kvd, size_t ng, size_t P);

// Symmetric int8 quantisation of n floats (n a multiple of 8): scale = max|x| / 127, q = round-to-nearest-even(x / scale).
// An all-zero input gives scale 0 and zeros.
void quantize_group_avx2(const float* x, int n, int8_t* q, float* scale);

// group_size 0: exact. Otherwise keys and values are fake-quantised in groups of group_size values.
void forward_ref(const Model& m, const Token* t, size_t L, double* out_all, int group_size = 0);
// Exposed so the tests can check the vector maths on its own.
float exp_avx2(float x);
float gelu_avx2(float x);
void step_avx2(const Model& m, Scratch& s, KvData& kv, const Token& tok, float* out);
// The page holding the new trade must already be in the table.
void step_paged_avx2(const Model& m, Scratch& s, PagedData& kv, const Token& tok, float* out);
void forward_avx2(const Model& m, Scratch& s, const Token* t, size_t L, size_t first_out, float* out);

}  // namespace nc::detail
