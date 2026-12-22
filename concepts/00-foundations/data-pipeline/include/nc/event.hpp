// Binary event file format. One file per instrument per day. Little endian, fixed-size records.
//
//   [ EventFileHeader : 48 bytes ][ Event : 40 bytes ] x count
//
// Prices and quantities are integers in units of 1e-8, so no floating point is stored.
#pragma once
#include <bit>
#include <cstdint>

namespace nc {

static_assert(std::endian::native == std::endian::little, "event files are little endian");

inline constexpr char kEventMagic[8] = {'N', 'C', 'E', 'V', 'E', 'N', 'T', '1'};
inline constexpr uint32_t kEventVersion = 1;
inline constexpr uint32_t kScale = 100000000;  // 1e8

struct EventFileHeader {
  char magic[8];
  uint32_t version;
  uint32_t record_size;
  char symbol[16];  // zero padded
  uint64_t count;
  uint32_t price_scale;
  uint32_t qty_scale;
};
static_assert(sizeof(EventFileHeader) == 48);

struct Event {
  uint64_t ts_ms;       // exchange time in milliseconds
  uint64_t agg_id;      // exchange aggregate trade id, orders trades inside one millisecond
  int64_t price_e8;
  int64_t qty_e8;
  uint8_t is_buyer_maker;  // 1 if the buyer was the resting side (the aggressor sold)
  uint8_t pad[7];
};
static_assert(sizeof(Event) == 40);

}  // namespace nc
