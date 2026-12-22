#include "nc/convert.hpp"

#include <string_view>

#include "nc/csv.hpp"
#include "nc/event_file.hpp"

namespace nc {

ConvertResult convert_csv(std::istream& in, const std::string& symbol, const std::string& out_path) {
  ConvertResult r;
  EventFileWriter w;
  if (!w.open(out_path, symbol, &r.error)) return r;

  std::string line;
  bool first = true;
  bool have_prev = false;
  uint64_t prev_ts = 0, prev_id = 0;
  while (std::getline(in, line)) {
    if (first) {
      first = false;
      if (line.find("agg_trade_id") != std::string::npos) {  // the header line
        ++r.header_lines;
        continue;
      }
    }
    if (line.empty() || line == "\r") continue;
    Event e;
    if (!parse_agg_trade_line(line, e)) {
      ++r.bad_lines;
      continue;
    }
    if (have_prev && (e.ts_ms < prev_ts || (e.ts_ms == prev_ts && e.agg_id < prev_id))) ++r.out_of_order;
    have_prev = true;
    prev_ts = e.ts_ms;
    prev_id = e.agg_id;
    if (!w.append(e)) {
      r.error = "write failed";
      return r;
    }
    ++r.rows;
  }
  if (!w.close(&r.error)) return r;
  if (r.bad_lines != 0) {
    r.error = "bad lines found";
    return r;
  }
  if (r.out_of_order != 0) {
    r.error = "rows out of order";
    return r;
  }
  r.ok = true;
  return r;
}

}  // namespace nc
