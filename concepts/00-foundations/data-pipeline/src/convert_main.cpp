// nc_convert SYMBOL OUT.nce < trades.csv
#include <cstdio>
#include <iostream>

#include "nc/convert.hpp"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: nc_convert SYMBOL OUT.nce < trades.csv\n");
    return 2;
  }
  std::ios::sync_with_stdio(false);
  const nc::ConvertResult r = nc::convert_csv(std::cin, argv[1], argv[2]);
  std::printf("%s rows=%llu header=%llu bad=%llu out_of_order=%llu %s%s\n", argv[1],
              static_cast<unsigned long long>(r.rows), static_cast<unsigned long long>(r.header_lines),
              static_cast<unsigned long long>(r.bad_lines), static_cast<unsigned long long>(r.out_of_order),
              r.ok ? "ok" : "FAILED: ", r.ok ? "" : r.error.c_str());
  return r.ok ? 0 : 1;
}
