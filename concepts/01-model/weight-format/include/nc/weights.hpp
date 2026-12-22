// Model weight file: written by Python (training), read by C++ (engine). Little endian.
//
//   magic "NCWEIGHT"
//   u32 version(1) model_type d_model n_layers n_heads d_ff window gru_hidden
//   u32 vocab[4]  n_targets  n_ret_edges n_size_edges n_dt_edges  n_tensors
//   f64 y_mean[n_targets] y_std[n_targets] ret_edges[] size_edges[] dt_edges[]
//   n_tensors x { char name[32]; u32 ndim; u32 dims[4]; u64 offset; u64 nbytes }   (offset is absolute)
//   float32 tensor data, each tensor starts on a 64-byte boundary
//   u64 FNV-1a checksum of every byte before it
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace nc {

enum ModelType : uint32_t { kTransformer = 1, kGru = 2 };

struct Tensor {
  std::vector<uint32_t> dims;
  std::vector<float> data;
  size_t numel() const;
};

struct Weights {
  uint32_t version = 1;
  uint32_t model_type = kTransformer;
  uint32_t d_model = 0, n_layers = 0, n_heads = 0, d_ff = 0, window = 0, gru_hidden = 0;
  uint32_t vocab[4] = {0, 0, 0, 0};  // price, size, dt, side
  std::vector<double> y_mean, y_std;
  std::vector<double> ret_edges, size_edges, dt_edges;
  std::map<std::string, Tensor> tensors;  // sorted by name
};

uint64_t fnv1a64(const void* data, size_t n);

// Loads and strictly validates the file: magic, version, checksum, counts, table ranges, alignment,
// sizes against dimensions, duplicate names, finite values, sorted edges, positive standard deviations.
bool load_weights(const std::string& path, Weights& out, std::string* err);
bool write_weights(const std::string& path, const Weights& w, std::string* err);

// Number of key/value heads of a transformer: read from the shape of blocks.0.qkv.weight, which has d + 2 * kv_heads * head_size
// rows (kv_heads == n_heads is the ordinary model, 3 * d rows; fewer is grouped-query attention, each key/value head shared
// by n_heads / kv_heads query heads). 0 if that tensor is missing or its shape fits no valid head count.
uint32_t kv_heads(const Weights& w);

// Checks that the tensors the engine needs exist with exactly the right shapes for the config.
bool check_shapes(const Weights& w, std::string* err);

}  // namespace nc
