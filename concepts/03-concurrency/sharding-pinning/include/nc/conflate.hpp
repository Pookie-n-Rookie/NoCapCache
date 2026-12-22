// Conflation: out of a batch of waiting trades, keep only the newest trade of each instrument.
// Old news is worthless once a newer trade of the same instrument is already waiting, so skipping it shortens the
// delay for the news that matters. The skipped trades are never seen by the model.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nc {

class Conflator {
 public:
  explicit Conflator(size_t instruments) : last_(instruments, 0) {}

  // keep[i] is set to 1 for the newest trade of each instrument in ev[0..n) and to 0 for every earlier one.
  // Order is preserved (the caller walks the batch front to back). Returns how many were kept.
  // `Ev` needs a member `instrument`.
  template <class Ev>
  size_t select(const Ev* ev, size_t n, uint8_t* keep) {
    // Pass 1 leaves, for every instrument that appears in this batch, the index of its newest trade. Entries of instruments
    // not in the batch are stale but never read: pass 2 only looks up instruments that pass 1 just wrote.
    for (size_t i = 0; i < n; ++i) last_[ev[i].instrument] = static_cast<uint32_t>(i);
    size_t kept = 0;
    for (size_t i = 0; i < n; ++i) {
      const bool k = last_[ev[i].instrument] == i;
      keep[i] = k ? 1 : 0;
      kept += k ? 1 : 0;
    }
    return kept;
  }

 private:
  std::vector<uint32_t> last_;
};

}  // namespace nc
