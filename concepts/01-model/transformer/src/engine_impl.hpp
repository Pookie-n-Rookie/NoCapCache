// Internal: packed model and scratch memory shared by the two implementations.
#pragma once
#include <vector>

#include "nc/engine.hpp"

namespace nc::detail {

struct Config {
  int d = 0, layers = 0, heads = 0, ff = 0, window = 0, hd = 0, targets = 0;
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
  std::vector<float> x, q, kt, v;      // x,q,v: [L][d]; kt: [d][lpad] (head h, dim e at row h*hd+e)
  std::vector<float> att, hbuf, fbuf, sbuf, tmp;
};

// Cached keys and values for one instrument. Layer l's keys are kt[l*d*cap ...] stored [d][cap] and its values
// v[l*cap*d ...] stored [slot][d]; position p lives in slot p % cap.
struct KvData {
  size_t n = 0;    // tokens seen so far
  size_t cap = 0;  // slots per layer, a multiple of 8, at least the attention window
  CacheFormat fmt = CacheFormat::Fp32;
  size_t gs = 0, ng = 0;  // int8: values sharing one scale, and number of such groups per vector (d / gs)
  std::vector<float> kt, v;           // Fp32
  std::vector<int8_t> kt8, v8;        // Int8: keys [layer][d][cap], values [layer][cap][d]
  std::vector<float> ks, vs;          // Int8 scales: keys [layer][ng][cap], values [layer][cap][ng]
};

// Symmetric int8 quantisation of n floats (n a multiple of 8): scale = max|x| / 127, q = round-to-nearest-even(x / scale).
// An all-zero input gives scale 0 and zeros.
void quantize_group_avx2(const float* x, int n, int8_t* q, float* scale);

// group_size 0: exact. Otherwise keys and values are fake-quantised in groups of group_size values.
void forward_ref(const Model& m, const Token* t, size_t L, double* out_all, int group_size = 0);
// Exposed so the tests can check the vector maths on its own.
float exp_avx2(float x);
float gelu_avx2(float x);
void step_avx2(const Model& m, Scratch& s, KvData& kv, const Token& tok, float* out);
void forward_avx2(const Model& m, Scratch& s, const Token* t, size_t L, size_t first_out, float* out);

}  // namespace nc::detail
