#include "nc/event_file.hpp"

#include <cstring>
#include <filesystem>

namespace nc {

static void set_err(std::string* err, const std::string& m) {
  if (err) *err = m;
}

// ---- writer ----------------------------------------------------------------------------------

EventFileWriter::~EventFileWriter() {
  if (f_) std::fclose(f_);
}

bool EventFileWriter::open(const std::string& path, const std::string& symbol, std::string* err) {
  if (symbol.empty() || symbol.size() > 15) {
    set_err(err, "symbol must be 1 to 15 characters");
    return false;
  }
  f_ = std::fopen(path.c_str(), "wb");
  if (!f_) {
    set_err(err, "cannot open for writing: " + path);
    return false;
  }
  symbol_ = symbol;
  count_ = 0;
  buf_.clear();
  buf_.reserve(65536);
  EventFileHeader h{};
  std::memcpy(h.magic, kEventMagic, 8);
  h.version = kEventVersion;
  h.record_size = sizeof(Event);
  std::memcpy(h.symbol, symbol.data(), symbol.size());
  h.count = 0;
  h.price_scale = kScale;
  h.qty_scale = kScale;
  if (std::fwrite(&h, sizeof h, 1, f_) != 1) {
    set_err(err, "header write failed");
    return false;
  }
  return true;
}

bool EventFileWriter::flush() {
  if (buf_.empty()) return true;
  const bool ok = std::fwrite(buf_.data(), sizeof(Event), buf_.size(), f_) == buf_.size();
  buf_.clear();
  return ok;
}

bool EventFileWriter::append(const Event& e) {
  buf_.push_back(e);
  ++count_;
  if (buf_.size() >= 65536) return flush();
  return true;
}

bool EventFileWriter::close(std::string* err) {
  if (!f_) return false;
  bool ok = flush();
  EventFileHeader h{};
  std::memcpy(h.magic, kEventMagic, 8);
  h.version = kEventVersion;
  h.record_size = sizeof(Event);
  std::memcpy(h.symbol, symbol_.data(), symbol_.size());
  h.count = count_;
  h.price_scale = kScale;
  h.qty_scale = kScale;
  ok = ok && std::fseek(f_, 0, SEEK_SET) == 0 && std::fwrite(&h, sizeof h, 1, f_) == 1;
  ok = (std::fclose(f_) == 0) && ok;
  f_ = nullptr;
  if (!ok) set_err(err, "write failed while finishing the file");
  return ok;
}

// ---- reader ----------------------------------------------------------------------------------

EventFileReader::~EventFileReader() {
  if (f_) std::fclose(f_);
}

bool EventFileReader::open(const std::string& path, std::string* err) {
  std::error_code ec;
  const uint64_t size = std::filesystem::file_size(path, ec);
  if (ec) {
    set_err(err, "cannot stat: " + path);
    return false;
  }
  if (size < sizeof(EventFileHeader)) {
    set_err(err, "file shorter than the header: " + path);
    return false;
  }
  f_ = std::fopen(path.c_str(), "rb");
  if (!f_) {
    set_err(err, "cannot open: " + path);
    return false;
  }
  std::setvbuf(f_, nullptr, _IOFBF, 1 << 16);  // 64 KB each: 1,300 open files stay under 100 MB
  if (std::fread(&hdr_, sizeof hdr_, 1, f_) != 1) {
    set_err(err, "cannot read header: " + path);
    return false;
  }
  if (std::memcmp(hdr_.magic, kEventMagic, 8) != 0) {
    set_err(err, "bad magic: " + path);
    return false;
  }
  if (hdr_.version != kEventVersion || hdr_.record_size != sizeof(Event)) {
    set_err(err, "unsupported version or record size: " + path);
    return false;
  }
  if (size != sizeof(EventFileHeader) + hdr_.count * sizeof(Event)) {
    set_err(err, "file size does not match the header count (truncated or corrupt): " + path);
    return false;
  }
  read_ = 0;
  return true;
}

bool EventFileReader::next(Event& e) {
  if (read_ >= hdr_.count) return false;
  if (std::fread(&e, sizeof e, 1, f_) != 1) return false;
  ++read_;
  return true;
}

// ---- merge -----------------------------------------------------------------------------------

void MergeReader::refill(uint32_t src) {
  Event e;
  if (!readers_[src]->next(e)) return;
  const Item prev = last_[src];
  if (e.ts_ms < prev.ts || (e.ts_ms == prev.ts && e.agg_id < prev.agg)) ++violations_;
  last_[src] = {e.ts_ms, e.agg_id, src};
  pending_[src] = e;
  heap_.push({e.ts_ms, e.agg_id, src});
}

bool MergeReader::open(const std::vector<std::string>& paths, std::string* err) {
  readers_.clear();
  pending_.assign(paths.size(), Event{});
  last_.assign(paths.size(), Item{0, 0, 0});
  heap_ = {};
  violations_ = 0;
  for (const auto& p : paths) {
    auto r = std::make_unique<EventFileReader>();
    if (!r->open(p, err)) return false;
    readers_.push_back(std::move(r));
  }
  for (uint32_t i = 0; i < readers_.size(); ++i) refill(i);
  return true;
}

bool MergeReader::next(MergedEvent& out) {
  if (heap_.empty()) return false;
  const Item top = heap_.top();
  heap_.pop();
  out.e = pending_[top.src];
  out.source = top.src;
  refill(top.src);
  return true;
}

}  // namespace nc
