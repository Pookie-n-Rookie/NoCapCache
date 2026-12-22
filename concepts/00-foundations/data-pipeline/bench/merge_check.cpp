// merge_check DIR_OR_FILES...   Merges event files, verifies global time order, reports throughput.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "nc/event_file.hpp"

int main(int argc, char** argv) {
  std::vector<std::string> paths;
  for (int i = 1; i < argc; ++i) {
    std::filesystem::path p(argv[i]);
    if (std::filesystem::is_directory(p)) {
      for (const auto& e : std::filesystem::recursive_directory_iterator(p))
        if (e.is_regular_file() && e.path().extension() == ".nce") paths.push_back(e.path().string());
    } else {
      paths.push_back(p.string());
    }
  }
  if (paths.empty()) {
    std::fprintf(stderr, "usage: merge_check DIR_OR_FILES...\n");
    return 2;
  }
  std::sort(paths.begin(), paths.end());

  std::string err;
  nc::MergeReader m;
  if (!m.open(paths, &err)) {
    std::fprintf(stderr, "open failed: %s (with many files, raise the open-file limit: ulimit -n 4096)\n", err.c_str());
    return 1;
  }
  const auto t0 = std::chrono::steady_clock::now();
  nc::MergedEvent ev;
  uint64_t n = 0, global_violations = 0, last_ts = 0;
  while (m.next(ev)) {
    if (ev.e.ts_ms < last_ts) ++global_violations;
    last_ts = ev.e.ts_ms;
    ++n;
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("files=%zu events=%llu global_order_violations=%llu per_file_violations=%llu %.2f s (%.1f M events/s)\n",
              paths.size(), static_cast<unsigned long long>(n), static_cast<unsigned long long>(global_violations),
              static_cast<unsigned long long>(m.order_violations()), s, s > 0 ? static_cast<double>(n) / s / 1e6 : 0.0);
  return (global_violations == 0 && m.order_violations() == 0) ? 0 : 1;
}
