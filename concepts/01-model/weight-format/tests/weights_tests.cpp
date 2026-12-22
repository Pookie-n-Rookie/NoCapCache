#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "nc/test.hpp"
#include "nc/weights.hpp"

namespace fs = std::filesystem;
using namespace nc;

namespace {

struct TempDir {
  fs::path p;
  TempDir() {
    static std::random_device rd;
    p = fs::temp_directory_path() / ("nc_weights_test_" + std::to_string(rd()) + std::to_string(rd()));
    fs::create_directories(p);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(p, ec);
  }
  std::string file(const std::string& n) const { return (p / n).string(); }
};

void add(Weights& w, const std::string& name, std::vector<uint32_t> dims, std::mt19937& rng) {
  Tensor t;
  t.dims = dims;
  t.data.resize(t.numel());
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  for (auto& x : t.data) x = u(rng);
  w.tensors[name] = std::move(t);
}

Weights make_transformer() {
  std::mt19937 rng(1);
  Weights w;
  w.model_type = kTransformer;
  w.d_model = 8;
  w.n_layers = 2;
  w.n_heads = 2;
  w.d_ff = 16;
  w.window = 16;
  w.vocab[0] = 17, w.vocab[1] = 16, w.vocab[2] = 12, w.vocab[3] = 2;
  w.y_mean = {0.5, 2.5};
  w.y_std = {0.25, 1.5};
  w.ret_edges = {0.1, 0.2, 0.5};
  w.size_edges = {1, 2, 3, 4};
  w.dt_edges = {1, 5};
  const uint32_t d = 8, ff = 16;
  add(w, "embed.emb_price.weight", {17, d}, rng);
  add(w, "embed.emb_size.weight", {16, d}, rng);
  add(w, "embed.emb_dt.weight", {12, d}, rng);
  add(w, "embed.emb_side.weight", {2, d}, rng);
  for (int i = 0; i < 2; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    add(w, p + "ln1.weight", {d}, rng);
    add(w, p + "ln1.bias", {d}, rng);
    add(w, p + "qkv.weight", {3 * d, d}, rng);
    add(w, p + "qkv.bias", {3 * d}, rng);
    add(w, p + "proj.weight", {d, d}, rng);
    add(w, p + "proj.bias", {d}, rng);
    add(w, p + "ln2.weight", {d}, rng);
    add(w, p + "ln2.bias", {d}, rng);
    add(w, p + "fc1.weight", {ff, d}, rng);
    add(w, p + "fc1.bias", {ff}, rng);
    add(w, p + "fc2.weight", {d, ff}, rng);
    add(w, p + "fc2.bias", {d}, rng);
  }
  add(w, "ln_f.weight", {d}, rng);
  add(w, "ln_f.bias", {d}, rng);
  add(w, "head.weight", {2, d}, rng);
  add(w, "head.bias", {2}, rng);
  return w;
}

Weights make_gru() {
  std::mt19937 rng(2);
  Weights w;
  w.model_type = kGru;
  w.d_model = 8;
  w.gru_hidden = 12;
  w.vocab[0] = 17, w.vocab[1] = 16, w.vocab[2] = 12, w.vocab[3] = 2;
  w.y_mean = {0, 0};
  w.y_std = {1, 1};
  add(w, "embed.emb_price.weight", {17, 8}, rng);
  add(w, "embed.emb_size.weight", {16, 8}, rng);
  add(w, "embed.emb_dt.weight", {12, 8}, rng);
  add(w, "embed.emb_side.weight", {2, 8}, rng);
  add(w, "gru.weight_ih_l0", {36, 8}, rng);
  add(w, "gru.weight_hh_l0", {36, 12}, rng);
  add(w, "gru.bias_ih_l0", {36}, rng);
  add(w, "gru.bias_hh_l0", {36}, rng);
  add(w, "head.weight", {2, 12}, rng);
  add(w, "head.bias", {2}, rng);
  return w;
}

std::vector<uint8_t> read_all(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
void write_all(const std::string& path, const std::vector<uint8_t>& b) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}
void refix(std::vector<uint8_t>& b) {
  const uint64_t h = fnv1a64(b.data(), b.size() - 8);
  std::memcpy(b.data() + b.size() - 8, &h, 8);
}
template <class T>
void patch(std::vector<uint8_t>& b, size_t pos, T v) {
  std::memcpy(b.data() + pos, &v, sizeof v);
}

// Layout positions for make_transformer() (2 targets; edge counts 3, 4, 2).
constexpr size_t kHdr = 76;
constexpr size_t kYStd = kHdr + 8 * 2;
constexpr size_t kRetEdges = kHdr + 8 * 4;
constexpr size_t kTable = kHdr + 8 * (2 * 2 + 3 + 4 + 2);
constexpr size_t kEntry = 68;
size_t entry(size_t i) { return kTable + i * kEntry; }

struct Fixture {
  TempDir td;
  std::string path = td.file("w.ncw");
  std::vector<uint8_t> bytes;
  Fixture() {
    std::string err;
    write_weights(path, make_transformer(), &err);
    bytes = read_all(path);
  }
  // write the patched bytes (with a valid checksum unless keep_checksum) and try to load them
  bool loads(bool recompute = true, std::string* err = nullptr) {
    if (recompute) refix(bytes);
    write_all(path, bytes);
    Weights w;
    return load_weights(path, w, err);
  }
};

}  // namespace

NC_TEST(fnv_known_vectors) {
  NC_CHECK_EQ(fnv1a64("", 0), 0xcbf29ce484222325ull);
  NC_CHECK_EQ(fnv1a64("a", 1), 0xaf63dc4c8601ec8cull);
  NC_CHECK_EQ(fnv1a64("foobar", 6), 0x85944171f73967e8ull);
}

NC_TEST(round_trip_is_bit_exact) {
  TempDir td;
  const Weights a = make_transformer();
  std::string err;
  NC_CHECK(write_weights(td.file("a.ncw"), a, &err));
  Weights b;
  NC_CHECK(load_weights(td.file("a.ncw"), b, &err));
  NC_CHECK_EQ(b.version, a.version);
  NC_CHECK_EQ(b.model_type, a.model_type);
  NC_CHECK_EQ(b.d_model, a.d_model);
  NC_CHECK_EQ(b.n_layers, a.n_layers);
  NC_CHECK_EQ(b.n_heads, a.n_heads);
  NC_CHECK_EQ(b.d_ff, a.d_ff);
  NC_CHECK_EQ(b.window, a.window);
  for (int i = 0; i < 4; ++i) NC_CHECK_EQ(b.vocab[i], a.vocab[i]);
  NC_CHECK(b.y_mean == a.y_mean);
  NC_CHECK(b.y_std == a.y_std);
  NC_CHECK(b.ret_edges == a.ret_edges);
  NC_CHECK(b.size_edges == a.size_edges);
  NC_CHECK(b.dt_edges == a.dt_edges);
  NC_CHECK_EQ(b.tensors.size(), a.tensors.size());
  for (const auto& kv : a.tensors) {
    auto it = b.tensors.find(kv.first);
    NC_CHECK(it != b.tensors.end());
    if (it == b.tensors.end()) continue;
    NC_CHECK(it->second.dims == kv.second.dims);
    NC_CHECK(it->second.data.size() == kv.second.data.size());
    NC_CHECK(std::memcmp(it->second.data.data(), kv.second.data.data(), kv.second.data.size() * 4) == 0);
  }
}

NC_TEST(file_layout_is_64_byte_aligned) {
  Fixture f;
  NC_CHECK_EQ((f.bytes.size() - 8) % 64, 0u);  // padded body, then the 8-byte checksum
  for (size_t i = 0; i < make_transformer().tensors.size(); ++i) {
    uint64_t off;
    std::memcpy(&off, f.bytes.data() + entry(i) + 52, 8);
    NC_CHECK_EQ(off % 64, 0u);
  }
}

NC_TEST(shape_check_accepts_valid_models) {
  std::string err;
  NC_CHECK(check_shapes(make_transformer(), &err));
  NC_CHECK(check_shapes(make_gru(), &err));
}

NC_TEST(shape_check_rejects_bad_models) {
  std::string err;
  Weights w = make_transformer();
  w.tensors.erase("blocks.1.fc2.bias");
  NC_CHECK(!check_shapes(w, &err));
  w = make_transformer();
  w.tensors["blocks.0.qkv.weight"].dims = {8, 24};  // transposed
  NC_CHECK(!check_shapes(w, &err));
  w = make_transformer();
  w.tensors["extra.tensor"] = w.tensors["ln_f.bias"];
  NC_CHECK(!check_shapes(w, &err));
  w = make_gru();
  w.tensors["gru.weight_hh_l0"].dims = {36, 8};
  NC_CHECK(!check_shapes(w, &err));
  w = make_transformer();
  w.n_heads = 3;  // 8 is not divisible by 3
  NC_CHECK(!check_shapes(w, &err));
}

NC_TEST(rejects_missing_file) {
  Weights w;
  std::string err;
  NC_CHECK(!load_weights("/nonexistent/path/w.ncw", w, &err));
  NC_CHECK(!err.empty());
}

NC_TEST(rejects_corruption_and_truncation) {
  {
    Fixture f;
    f.bytes[f.bytes.size() - 100] ^= 0x01;  // flip a bit without fixing the checksum
    std::string err;
    NC_CHECK(!f.loads(false, &err));
    NC_CHECK(err.find("checksum") != std::string::npos);
  }
  {
    Fixture f;
    f.bytes.resize(f.bytes.size() - 64);
    NC_CHECK(!f.loads(false));
  }
  {
    Fixture f;
    f.bytes.resize(10);
    NC_CHECK(!f.loads(false));
  }
}

NC_TEST(rejects_bad_header_fields) {
  {
    Fixture f;
    f.bytes[0] = 'X';
    std::string err;
    NC_CHECK(!f.loads(true, &err));
    NC_CHECK(err.find("magic") != std::string::npos);
  }
  {
    Fixture f;
    patch<uint32_t>(f.bytes, 8, 2);  // version
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    patch<uint32_t>(f.bytes, 12, 9);  // model type
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    patch<uint32_t>(f.bytes, 72, 5000);  // tensor count
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    patch<uint32_t>(f.bytes, 56, 0);  // zero targets
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    patch<uint32_t>(f.bytes, 60, 100000);  // absurd edge count
    NC_CHECK(!f.loads());
  }
}

NC_TEST(rejects_bad_statistics_and_edges) {
  {
    Fixture f;
    patch<double>(f.bytes, kYStd, 0.0);  // std must be positive
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    patch<double>(f.bytes, kYStd, std::numeric_limits<double>::quiet_NaN());
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    patch<double>(f.bytes, kRetEdges, 9.0);  // first edge larger than the second: not sorted
    NC_CHECK(!f.loads());
  }
}

NC_TEST(rejects_bad_tensor_table) {
  const size_t n = make_transformer().tensors.size();
  NC_CHECK(n > 3);
  {
    Fixture f;
    uint64_t off;
    std::memcpy(&off, f.bytes.data() + entry(2) + 52, 8);
    patch<uint64_t>(f.bytes, entry(2) + 52, off + 1);  // misaligned
    std::string err;
    NC_CHECK(!f.loads(true, &err));
    NC_CHECK(err.find("aligned") != std::string::npos);
  }
  {
    Fixture f;
    uint64_t nb;
    std::memcpy(&nb, f.bytes.data() + entry(1) + 60, 8);
    patch<uint64_t>(f.bytes, entry(1) + 60, nb + 4);  // size does not match dims
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    patch<uint64_t>(f.bytes, entry(1) + 52, uint64_t{1} << 40);  // far outside the file
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    uint64_t off0;
    std::memcpy(&off0, f.bytes.data() + entry(0) + 52, 8);
    patch<uint64_t>(f.bytes, entry(1) + 52, off0);  // two tensors share the same bytes
    std::string err;
    NC_CHECK(!f.loads(true, &err));
    NC_CHECK(err.find("overlap") != std::string::npos);
  }
  {
    Fixture f;
    std::memcpy(f.bytes.data() + entry(1), f.bytes.data() + entry(0), 32);  // duplicate name
    std::string err;
    NC_CHECK(!f.loads(true, &err));
    NC_CHECK(err.find("duplicate") != std::string::npos);
  }
  {
    Fixture f;
    patch<uint32_t>(f.bytes, entry(0) + 32, 0);  // ndim 0
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    patch<uint32_t>(f.bytes, entry(0) + 32, 5);  // ndim 5
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    patch<uint32_t>(f.bytes, entry(0) + 36, 0);  // a zero dimension
    NC_CHECK(!f.loads());
  }
  {
    Fixture f;
    std::memset(f.bytes.data() + entry(0), 'z', 32);  // name without a terminator
    NC_CHECK(!f.loads());
  }
}

NC_TEST(rejects_bad_files_that_a_correct_writer_could_still_produce) {
  TempDir td;
  Weights ok;
  std::string err;
  auto bad = [&](const Weights& w, const char* what) {
    NC_CHECK(write_weights(td.file("x.ncw"), w, &err));
    Weights back;
    const bool loaded = load_weights(td.file("x.ncw"), back, &err);
    if (loaded) std::printf("    accepted but should be rejected: %s\n", what);
    NC_CHECK(!loaded);
  };
  Weights w = make_transformer();
  w.y_mean.clear();
  w.y_std.clear();
  bad(w, "zero targets");
  w = make_transformer();
  w.y_mean.assign(17, 0.0);
  w.y_std.assign(17, 1.0);
  bad(w, "17 targets");
  w = make_transformer();
  w.y_std[1] = std::numeric_limits<double>::infinity();
  bad(w, "infinite std");
  w = make_transformer();
  w.y_mean[0] = std::numeric_limits<double>::quiet_NaN();
  bad(w, "NaN mean");
  w = make_transformer();
  w.size_edges[1] = std::numeric_limits<double>::infinity();
  bad(w, "infinite edge");
  // The same writer must produce a valid, aligned file for any number of tensors.
  for (int n = 1; n <= 9; ++n) {
    Weights s;
    s.y_mean = {0};
    s.y_std = {1};
    std::mt19937 rng(n);
    for (int i = 0; i < n; ++i) add(s, "t" + std::to_string(i), {static_cast<uint32_t>(3 + i)}, rng);
    NC_CHECK(write_weights(td.file("n.ncw"), s, &err));
    Weights back;
    NC_CHECK(load_weights(td.file("n.ncw"), back, &err));
    NC_CHECK_EQ(back.tensors.size(), static_cast<size_t>(n));
  }
}

NC_TEST(rejects_single_field_patches_one_check_at_a_time) {
  {
    Fixture f;  // 200 tensors claimed: the table cannot fit in the file
    patch<uint32_t>(f.bytes, 72, 200);
    std::string err;
    NC_CHECK(!f.loads(true, &err));
  }
  {
    Fixture f;  // one dimension shrunk: data still in range, byte size no longer matches
    uint32_t d0;
    std::memcpy(&d0, f.bytes.data() + entry(1) + 36, 4);
    patch<uint32_t>(f.bytes, entry(1) + 36, d0 - 1);
    std::string err;
    NC_CHECK(!f.loads(true, &err));
    NC_CHECK(err.find("byte size") != std::string::npos);
  }
  {
    Fixture f;  // tensor data placed inside the header
    patch<uint64_t>(f.bytes, entry(0) + 52, 0);
    std::string err;
    NC_CHECK(!f.loads(true, &err));
    NC_CHECK(err.find("range") != std::string::npos);
  }
  {
    Fixture f;  // dims and byte size agree, but the block runs far past the end of the file
    patch<uint32_t>(f.bytes, entry(0) + 32, 2);
    patch<uint32_t>(f.bytes, entry(0) + 36, 1000);
    patch<uint32_t>(f.bytes, entry(0) + 40, 1000);
    patch<uint64_t>(f.bytes, entry(0) + 60, 4000000);
    std::string err;
    NC_CHECK(!f.loads(true, &err));
    NC_CHECK(err.find("range") != std::string::npos);
  }
  {
    Fixture f;  // a fifth dimension is not allowed
    patch<uint32_t>(f.bytes, entry(0) + 32, 5);
    std::string err;
    NC_CHECK(!f.loads(true, &err));
  }
}

NC_TEST(rejects_non_finite_weights) {
  Fixture f;
  uint64_t off;
  std::memcpy(&off, f.bytes.data() + entry(0) + 52, 8);
  patch<float>(f.bytes, off, std::numeric_limits<float>::infinity());
  std::string err;
  NC_CHECK(!f.loads(true, &err));
  NC_CHECK(err.find("non-finite") != std::string::npos);
}

NC_TEST(writer_rejects_bad_input) {
  TempDir td;
  std::string err;
  Weights w = make_transformer();
  w.tensors[std::string(40, 'x')] = w.tensors["ln_f.bias"];  // name too long
  NC_CHECK(!write_weights(td.file("a.ncw"), w, &err));
  w = make_transformer();
  w.tensors["ln_f.bias"].dims = {99};  // dims do not match the data
  NC_CHECK(!write_weights(td.file("b.ncw"), w, &err));
  NC_CHECK(!write_weights("/nonexistent/dir/w.ncw", make_transformer(), &err));
}
