// A fixed set of equal-sized pages, allocated once. Handing a page out and taking it back are O(1) and never
// touch the heap. One pool belongs to one worker thread (no locking); each page comes back zeroed.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nc {

class PagePool {
 public:
  static constexpr uint32_t kNone = 0xFFFFFFFFu;

  PagePool();
  ~PagePool();
  PagePool(const PagePool&) = delete;
  PagePool& operator=(const PagePool&) = delete;

  // Allocates and zeroes n_pages * page_bytes, 64-byte aligned. page_bytes must be a positive multiple of 64.
  bool init(size_t page_bytes, size_t n_pages, std::string* err);

  // Takes a page off the free list and zeroes it. Returns kNone (and counts a failure) if none are free that are not
  // already promised to someone by reserve().
  uint32_t acquire();

  // Promises n pages to one caller: they stay on the free list but acquire() will not give them to anyone else.
  // All or nothing: returns false (counting a failure, promising nothing) unless n pages are free and unpromised.
  bool reserve(size_t n);
  // Gives back part of a promise that was not used.
  bool unreserve(size_t n);
  // Takes a page that was promised. Returns kNone only if nothing is reserved (a caller bug).
  uint32_t acquire_reserved();
  // Puts a page back. Returns false, changing nothing, for an id out of range or a page that is already free.
  bool release(uint32_t id);

  uint8_t* data(uint32_t id) { return base_ + static_cast<size_t>(id) * page_bytes_; }
  const uint8_t* data(uint32_t id) const { return base_ + static_cast<size_t>(id) * page_bytes_; }

  size_t page_bytes() const { return page_bytes_; }
  size_t capacity() const { return n_pages_; }
  size_t in_use() const { return n_pages_ - top_; }
  size_t free_pages() const { return top_; }          // includes pages that are promised but not yet taken
  size_t reserved() const { return reserved_; }
  size_t available() const { return top_ - reserved_; }  // free and not promised
  size_t high_water() const { return high_water_; }   // most pages ever in use at once
  size_t failed_acquires() const { return failed_; }  // acquire() calls that found the pool empty
  size_t bytes_total() const { return page_bytes_ * n_pages_; }

 private:
  uint32_t take();  // pops a page, zeroes it, updates the counters
  struct AlignedFree {
    void operator()(uint8_t* p) const;
  };
  std::unique_ptr<uint8_t, AlignedFree> mem_;
  uint8_t* base_ = nullptr;
  size_t page_bytes_ = 0, n_pages_ = 0, top_ = 0, reserved_ = 0, high_water_ = 0, failed_ = 0;
  std::vector<uint32_t> free_;  // stack of free page ids; the first `top_` entries are valid
  std::vector<uint8_t> used_;   // 1 if the page is handed out
};

}  // namespace nc
