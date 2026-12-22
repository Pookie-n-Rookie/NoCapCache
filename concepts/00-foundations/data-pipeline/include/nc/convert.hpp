// Stream-convert Binance aggTrades CSV into the binary event format.
#pragma once
#include <cstdint>
#include <istream>
#include <string>

namespace nc {

struct ConvertResult {
  bool ok = false;
  uint64_t rows = 0;          // data rows written
  uint64_t header_lines = 0;  // header lines skipped (0 or 1)
  uint64_t bad_lines = 0;     // lines that could not be parsed
  uint64_t out_of_order = 0;  // rows earlier than the previous row (by time, then trade id)
  std::string error;
};

// Reads CSV text from `in` and writes `out_path`. A row counts as out of order if it sorts before the
// previous row. The conversion fails (ok == false) if any line is bad or out of order, so a damaged
// day is never silently used.
ConvertResult convert_csv(std::istream& in, const std::string& symbol, const std::string& out_path);

}  // namespace nc
