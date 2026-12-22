#include "nc/weights.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>

namespace nc {

namespace {

constexpr char kMagic[8] = {'N', 'C', 'W', 'E', 'I', 'G', 'H', 'T'};
constexpr size_t kNameBytes = 32;
constexpr size_t kEntryBytes = kNameBytes + 4 + 16 + 8 + 8;  // 68
constexpr uint32_t kMaxTensors = 1024, kMaxEdges = 4096, kMaxTargets = 16;

void set_err(std::string* e, const std::string& m) {
  if (e) *e = m;
}

struct Reader {
  const uint8_t* p;
  size_t n, pos = 0;
  bool ok = true;
  template <class T>
  T get() {
    T v{};
    if (pos + sizeof(T) > n) {
      ok = false;
      return v;
    }
    std::memcpy(&v, p + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }
  bool bytes(void* dst, size_t k) {
    if (pos + k > n) return ok = false;
    std::memcpy(dst, p + pos, k);
    pos += k;
    return true;
  }
};

template <class T>
void put(std::vector<uint8_t>& b, T v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  b.insert(b.end(), p, p + sizeof(T));
}

bool sorted(const std::vector<double>& v) {
  for (size_t i = 0; i < v.size(); ++i)
    if (!std::isfinite(v[i]) || (i && v[i] < v[i - 1])) return false;
  return true;
}

}  // namespace

size_t Tensor::numel() const {
  size_t n = 1;
  for (uint32_t d : dims) n *= d;
  return n;
}

uint64_t fnv1a64(const void* data, size_t n) {
  uint64_t h = 14695981039346656037ull;
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

bool load_weights(const std::string& path, Weights& w, std::string* err) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return set_err(err, "cannot open: " + path), false;
  std::vector<uint8_t> buf;
  uint8_t chunk[65536];
  size_t k;
  while ((k = std::fread(chunk, 1, sizeof chunk, f)) > 0) buf.insert(buf.end(), chunk, chunk + k);
  std::fclose(f);

  if (buf.size() < 8 + 8) return set_err(err, "file too short"), false;
  if (std::memcmp(buf.data(), kMagic, 8) != 0) return set_err(err, "bad magic"), false;
  uint64_t stored;
  std::memcpy(&stored, buf.data() + buf.size() - 8, 8);
  if (fnv1a64(buf.data(), buf.size() - 8) != stored) return set_err(err, "checksum mismatch (corrupt or truncated)"), false;
  const size_t body = buf.size() - 8;  // data must end before the checksum

  Reader r{buf.data(), body};
  char magic[8];
  r.bytes(magic, 8);
  Weights o;
  o.version = r.get<uint32_t>();
  o.model_type = r.get<uint32_t>();
  o.d_model = r.get<uint32_t>();
  o.n_layers = r.get<uint32_t>();
  o.n_heads = r.get<uint32_t>();
  o.d_ff = r.get<uint32_t>();
  o.window = r.get<uint32_t>();
  o.gru_hidden = r.get<uint32_t>();
  for (auto& v : o.vocab) v = r.get<uint32_t>();
  const uint32_t n_targets = r.get<uint32_t>();
  const uint32_t n_ret = r.get<uint32_t>(), n_size = r.get<uint32_t>(), n_dt = r.get<uint32_t>();
  const uint32_t n_tensors = r.get<uint32_t>();
  if (!r.ok) return set_err(err, "header truncated"), false;
  if (o.version != 1) return set_err(err, "unsupported version"), false;
  if (o.model_type != kTransformer && o.model_type != kGru) return set_err(err, "unknown model type"), false;
  if (n_targets == 0 || n_targets > kMaxTargets) return set_err(err, "bad target count"), false;
  if (n_ret > kMaxEdges || n_size > kMaxEdges || n_dt > kMaxEdges) return set_err(err, "too many bucket edges"), false;
  if (n_tensors > kMaxTensors) return set_err(err, "too many tensors"), false;

  auto read_f64 = [&](std::vector<double>& v, uint32_t n) {
    v.resize(n);
    for (auto& x : v) x = r.get<double>();
  };
  read_f64(o.y_mean, n_targets);
  read_f64(o.y_std, n_targets);
  read_f64(o.ret_edges, n_ret);
  read_f64(o.size_edges, n_size);
  read_f64(o.dt_edges, n_dt);
  if (!r.ok) return set_err(err, "header truncated"), false;
  for (double s : o.y_std)
    if (!(s > 0) || !std::isfinite(s)) return set_err(err, "target std must be positive and finite"), false;
  for (double m : o.y_mean)
    if (!std::isfinite(m)) return set_err(err, "target mean not finite"), false;
  if (!sorted(o.ret_edges) || !sorted(o.size_edges) || !sorted(o.dt_edges))
    return set_err(err, "bucket edges must be finite and sorted"), false;

  const size_t table_end = r.pos + static_cast<size_t>(n_tensors) * kEntryBytes;
  if (table_end > body) return set_err(err, "tensor table truncated"), false;
  struct Entry {
    std::string name;
    uint32_t ndim, dims[4];
    uint64_t offset, nbytes;
  };
  std::vector<Entry> table;
  std::set<std::string> seen;
  for (uint32_t i = 0; i < n_tensors; ++i) {
    Entry e{};
    char nm[kNameBytes];
    r.bytes(nm, kNameBytes);
    if (std::memchr(nm, 0, kNameBytes) == nullptr) return set_err(err, "tensor name not terminated"), false;
    e.name = nm;
    e.ndim = r.get<uint32_t>();
    for (auto& d : e.dims) d = r.get<uint32_t>();
    e.offset = r.get<uint64_t>();
    e.nbytes = r.get<uint64_t>();
    if (e.name.empty()) return set_err(err, "empty tensor name"), false;
    if (!seen.insert(e.name).second) return set_err(err, "duplicate tensor name: " + e.name), false;
    if (e.ndim < 1 || e.ndim > 4) return set_err(err, "bad ndim for " + e.name), false;
    uint64_t numel = 1;
    for (uint32_t d = 0; d < e.ndim; ++d) {
      if (e.dims[d] == 0) return set_err(err, "zero dimension in " + e.name), false;
      numel *= e.dims[d];
      if (numel > (1ull << 28)) return set_err(err, "tensor too large: " + e.name), false;
    }
    for (uint32_t d = e.ndim; d < 4; ++d)
      if (e.dims[d] != 0) return set_err(err, "unused dims must be zero in " + e.name), false;
    if (e.nbytes != numel * 4) return set_err(err, "byte size does not match dims for " + e.name), false;
    if (e.offset % 64 != 0) return set_err(err, "tensor not 64-byte aligned: " + e.name), false;
    if (e.offset < table_end || e.offset > body || e.nbytes > body - e.offset)
      return set_err(err, "tensor data out of range: " + e.name), false;
    table.push_back(e);
  }
  // data blocks must not overlap each other
  for (size_t a = 0; a < table.size(); ++a)
    for (size_t b = a + 1; b < table.size(); ++b)
      if (table[a].offset < table[b].offset + table[b].nbytes && table[b].offset < table[a].offset + table[a].nbytes)
        return set_err(err, "tensor data overlaps: " + table[a].name + " and " + table[b].name), false;
  for (const Entry& e : table) {
    Tensor t;
    t.dims.assign(e.dims, e.dims + e.ndim);
    t.data.resize(e.nbytes / 4);
    std::memcpy(t.data.data(), buf.data() + e.offset, e.nbytes);
    for (float v : t.data)
      if (!std::isfinite(v)) return set_err(err, "non-finite value in " + e.name), false;
    o.tensors[e.name] = std::move(t);
  }
  w = std::move(o);
  return true;
}

bool write_weights(const std::string& path, const Weights& w, std::string* err) {
  std::vector<uint8_t> b;
  b.insert(b.end(), kMagic, kMagic + 8);
  put<uint32_t>(b, w.version);
  put<uint32_t>(b, w.model_type);
  put<uint32_t>(b, w.d_model);
  put<uint32_t>(b, w.n_layers);
  put<uint32_t>(b, w.n_heads);
  put<uint32_t>(b, w.d_ff);
  put<uint32_t>(b, w.window);
  put<uint32_t>(b, w.gru_hidden);
  for (uint32_t v : w.vocab) put<uint32_t>(b, v);
  put<uint32_t>(b, static_cast<uint32_t>(w.y_mean.size()));
  put<uint32_t>(b, static_cast<uint32_t>(w.ret_edges.size()));
  put<uint32_t>(b, static_cast<uint32_t>(w.size_edges.size()));
  put<uint32_t>(b, static_cast<uint32_t>(w.dt_edges.size()));
  put<uint32_t>(b, static_cast<uint32_t>(w.tensors.size()));
  for (double v : w.y_mean) put<double>(b, v);
  for (double v : w.y_std) put<double>(b, v);
  for (double v : w.ret_edges) put<double>(b, v);
  for (double v : w.size_edges) put<double>(b, v);
  for (double v : w.dt_edges) put<double>(b, v);

  const size_t table_start = b.size();
  const size_t table_end = table_start + w.tensors.size() * kEntryBytes;
  size_t cursor = (table_end + 63) / 64 * 64;
  std::vector<size_t> offsets;
  for (const auto& kv : w.tensors) {
    offsets.push_back(cursor);
    cursor = (cursor + kv.second.data.size() * 4 + 63) / 64 * 64;
  }
  size_t i = 0;
  for (const auto& kv : w.tensors) {
    const Tensor& t = kv.second;
    if (kv.first.size() >= kNameBytes) return set_err(err, "tensor name too long: " + kv.first), false;
    if (t.dims.empty() || t.dims.size() > 4 || t.numel() != t.data.size())
      return set_err(err, "tensor dims do not match data: " + kv.first), false;
    char nm[kNameBytes] = {};
    std::memcpy(nm, kv.first.data(), kv.first.size());
    b.insert(b.end(), nm, nm + kNameBytes);
    put<uint32_t>(b, static_cast<uint32_t>(t.dims.size()));
    for (size_t d = 0; d < 4; ++d) put<uint32_t>(b, d < t.dims.size() ? t.dims[d] : 0);
    put<uint64_t>(b, offsets[i]);
    put<uint64_t>(b, t.data.size() * 4);
    ++i;
  }
  i = 0;
  for (const auto& kv : w.tensors) {
    b.resize(offsets[i], 0);
    const auto* p = reinterpret_cast<const uint8_t*>(kv.second.data.data());
    b.insert(b.end(), p, p + kv.second.data.size() * 4);
    ++i;
  }
  b.resize((b.size() + 63) / 64 * 64, 0);
  put<uint64_t>(b, fnv1a64(b.data(), b.size()));

  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return set_err(err, "cannot open for writing: " + path), false;
  const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
  const bool closed = std::fclose(f) == 0;
  if (!ok || !closed) return set_err(err, "write failed"), false;
  return true;
}

uint32_t kv_heads(const Weights& w) {
  const auto it = w.tensors.find("blocks.0.qkv.weight");
  if (it == w.tensors.end() || w.n_heads == 0 || w.d_model % w.n_heads != 0) return 0;
  const std::vector<uint32_t>& dm = it->second.dims;
  const uint32_t d = w.d_model, hd = d / w.n_heads;
  if (dm.size() != 2 || dm[1] != d || dm[0] <= d || (dm[0] - d) % 2 != 0) return 0;
  const uint32_t kvd = (dm[0] - d) / 2;
  if (kvd % hd != 0) return 0;
  const uint32_t kvh = kvd / hd;
  return (kvh == 0 || w.n_heads % kvh != 0) ? 0 : kvh;
}

bool check_shapes(const Weights& w, std::string* err) {
  auto need = [&](const std::string& name, std::vector<uint32_t> dims) {
    auto it = w.tensors.find(name);
    if (it == w.tensors.end()) return set_err(err, "missing tensor: " + name), false;
    if (it->second.dims != dims) return set_err(err, "wrong shape for " + name), false;
    return true;
  };
  const uint32_t d = w.d_model, nt = static_cast<uint32_t>(w.y_mean.size());
  if (d == 0 || nt == 0) return set_err(err, "config has zero sizes"), false;
  bool ok = need("embed.emb_price.weight", {w.vocab[0], d}) && need("embed.emb_size.weight", {w.vocab[1], d}) &&
            need("embed.emb_dt.weight", {w.vocab[2], d}) && need("embed.emb_side.weight", {w.vocab[3], d});
  if (!ok) return false;
  size_t expected = 4;
  if (w.model_type == kTransformer) {
    if (w.n_heads == 0 || d % w.n_heads != 0 || w.n_layers == 0 || w.d_ff == 0 || w.window == 0)
      return set_err(err, "bad transformer config"), false;
    const uint32_t kvh = kv_heads(w) ? kv_heads(w) : w.n_heads;  // an unreadable shape is reported by the checks below
    const uint32_t qkv_rows = d + 2 * kvh * (d / w.n_heads);
    for (uint32_t i = 0; i < w.n_layers; ++i) {
      const std::string p = "blocks." + std::to_string(i) + ".";
      if (!(need(p + "ln1.weight", {d}) && need(p + "ln1.bias", {d}) && need(p + "qkv.weight", {qkv_rows, d}) &&
            need(p + "qkv.bias", {qkv_rows}) && need(p + "proj.weight", {d, d}) && need(p + "proj.bias", {d}) &&
            need(p + "ln2.weight", {d}) && need(p + "ln2.bias", {d}) && need(p + "fc1.weight", {w.d_ff, d}) &&
            need(p + "fc1.bias", {w.d_ff}) && need(p + "fc2.weight", {d, w.d_ff}) && need(p + "fc2.bias", {d})))
        return false;
    }
    if (!(need("ln_f.weight", {d}) && need("ln_f.bias", {d}) && need("head.weight", {nt, d}) && need("head.bias", {nt})))
      return false;
    expected += static_cast<size_t>(w.n_layers) * 12 + 4;
  } else {
    const uint32_t h = w.gru_hidden;
    if (h == 0) return set_err(err, "bad gru config"), false;
    if (!(need("gru.weight_ih_l0", {3 * h, d}) && need("gru.weight_hh_l0", {3 * h, h}) && need("gru.bias_ih_l0", {3 * h}) &&
          need("gru.bias_hh_l0", {3 * h}) && need("head.weight", {nt, h}) && need("head.bias", {nt})))
      return false;
    expected += 6;
  }
  if (w.tensors.size() != expected) return set_err(err, "unexpected extra tensors"), false;
  return true;
}

}  // namespace nc
