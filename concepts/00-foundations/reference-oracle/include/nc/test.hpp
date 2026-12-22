// Tiny test framework: no dependencies, so the project builds anywhere.
#pragma once
#include <cstdio>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace nc::test {

struct Case {
  const char* name;
  std::function<void()> fn;
};

inline std::vector<Case>& registry() {
  static std::vector<Case> r;
  return r;
}

inline int& failures_in_case() {
  static int n = 0;
  return n;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

inline void report_failure(const char* file, int line, const std::string& msg) {
  std::fprintf(stderr, "    FAIL %s:%d  %s\n", file, line, msg.c_str());
  ++failures_in_case();
}

inline int run_all() {
  int failed_cases = 0;
  for (auto& c : registry()) {
    failures_in_case() = 0;
    c.fn();
    if (failures_in_case() == 0) {
      std::printf("[ ok ] %s\n", c.name);
    } else {
      std::printf("[FAIL] %s\n", c.name);
      ++failed_cases;
    }
  }
  std::printf("%zu cases, %d failed\n", registry().size(), failed_cases);
  return failed_cases == 0 ? 0 : 1;
}

}  // namespace nc::test

#define NC_TEST(name)                                                  \
  static void nc_case_##name();                                        \
  static ::nc::test::Registrar nc_reg_##name(#name, nc_case_##name);   \
  static void nc_case_##name()

#define NC_CHECK(cond)                                                              \
  do {                                                                              \
    if (!(cond)) ::nc::test::report_failure(__FILE__, __LINE__, "check failed: " #cond); \
  } while (0)

#define NC_CHECK_EQ(a, b)                                                           \
  do {                                                                              \
    auto va_ = (a);                                                                 \
    auto vb_ = (b);                                                                 \
    if (!(va_ == vb_)) {                                                            \
      std::ostringstream os_;                                                       \
      os_ << #a " == " #b "  got " << va_ << " vs " << vb_;                         \
      ::nc::test::report_failure(__FILE__, __LINE__, os_.str());                    \
    }                                                                               \
  } while (0)
