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

void forward_ref(const Model& m, const Token* t, size_t L, double* out_all);
// Exposed so the tests can check the vector maths on its own.
float exp_avx2(float x);
float gelu_avx2(float x);
void forward_avx2(const Model& m, Scratch& s, const Token* t, size_t L, size_t first_out, float* out);

}  // namespace nc::detail
