#include "nc/shard_server.hpp"

#include <algorithm>
#include <numeric>

namespace nc {

std::vector<uint32_t> assign_instruments(const ServerConfig& c) {
  std::vector<uint32_t> owner(c.instruments, 0);
  const size_t W = std::max<size_t>(1, c.workers);
  switch (c.assignment) {
    case Assignment::Hash:
      for (size_t i = 0; i < c.instruments; ++i) owner[i] = static_cast<uint32_t>(shard_hash(i) % W);
      break;
    case Assignment::RoundRobin:
      for (size_t i = 0; i < c.instruments; ++i) owner[i] = static_cast<uint32_t>(i % W);
      break;
    case Assignment::Balanced: {
      std::vector<size_t> order(c.instruments);
      std::iota(order.begin(), order.end(), size_t{0});
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return c.load_hint[a] > c.load_hint[b]; });
      std::vector<double> load(W, 0.0);
      for (size_t i : order) {
        const size_t k = static_cast<size_t>(std::min_element(load.begin(), load.end()) - load.begin());
        owner[i] = static_cast<uint32_t>(k);
        load[k] += c.load_hint[i];
      }
      break;
    }
  }
  return owner;
}

}  // namespace nc
