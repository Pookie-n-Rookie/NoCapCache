// Parsing of Binance aggTrades CSV lines:
//   agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker
#pragma once
#include <cstdint>
#include <string_view>

#include "nc/event.hpp"

namespace nc {

// Plain non-negative decimal ("27000.5", ".5", "5") to an integer count of 1e-8 units.
// Fails on signs, exponents, more than 8 decimals, more than 10 whole digits, or empty input.
bool parse_decimal_e8(std::string_view s, int64_t& out);

bool parse_u64(std::string_view s, uint64_t& out);

// Parses one data line (a trailing '\r' is tolerated). Returns false for anything malformed.
bool parse_agg_trade_line(std::string_view line, Event& out);

}  // namespace nc
