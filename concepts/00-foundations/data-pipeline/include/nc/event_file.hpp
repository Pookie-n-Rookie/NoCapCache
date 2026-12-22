// Writing, reading and merging binary event files.
#pragma once
#include <cstdio>
#include <memory>
#include <queue>
#include <string>
#include <vector>

#include "nc/event.hpp"

namespace nc {

class EventFileWriter {
 public:
  EventFileWriter() = default;
  EventFileWriter(const EventFileWriter&) = delete;
  EventFileWriter& operator=(const EventFileWriter&) = delete;
  ~EventFileWriter();

  bool open(const std::string& path, const std::string& symbol, std::string* err);
  bool append(const Event& e);
  // Writes the final count into the header and closes the file.
  bool close(std::string* err);
  uint64_t count() const { return count_; }

 private:
  FILE* f_ = nullptr;
  std::string symbol_;
  uint64_t count_ = 0;
  std::vector<Event> buf_;
  bool flush();
};

class EventFileReader {
 public:
  EventFileReader() = default;
  EventFileReader(const EventFileReader&) = delete;
  EventFileReader& operator=(const EventFileReader&) = delete;
  ~EventFileReader();

  // Checks magic, version, record size, and that the file size matches the header's count exactly.
  bool open(const std::string& path, std::string* err);
  bool next(Event& e);
  const EventFileHeader& header() const { return hdr_; }
  uint64_t remaining() const { return hdr_.count - read_; }

 private:
  FILE* f_ = nullptr;
  EventFileHeader hdr_{};
  uint64_t read_ = 0;
};

struct MergedEvent {
  Event e;
  uint32_t source;  // index of the file the event came from
};

// Streams events from many files in global time order, holding one pending event per file.
// Order is (time, source index, trade id), so it is fully deterministic.
class MergeReader {
 public:
  bool open(const std::vector<std::string>& paths, std::string* err);
  bool next(MergedEvent& out);
  // Counts events that were earlier than the previous event from the same file (should stay 0).
  uint64_t order_violations() const { return violations_; }

 private:
  struct Item {
    uint64_t ts, agg;
    uint32_t src;
    bool operator>(const Item& o) const {
      if (ts != o.ts) return ts > o.ts;
      if (src != o.src) return src > o.src;
      return agg > o.agg;
    }
  };
  std::vector<std::unique_ptr<EventFileReader>> readers_;
  std::vector<Event> pending_;
  std::vector<Item> last_;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap_;
  uint64_t violations_ = 0;
  void refill(uint32_t src);
};

}  // namespace nc
