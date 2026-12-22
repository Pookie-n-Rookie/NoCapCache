#include "nc/page_pool.hpp"

#include <cstdint>
#include <cstring>
#include <new>

namespace nc {

void PagePool::AlignedFree::operator()(uint8_t* p) const { ::operator delete[](p, std::align_val_t(64)); }

PagePool::PagePool() = default;
PagePool::~PagePool() = default;

bool PagePool::init(size_t page_bytes, size_t n_pages, std::string* err) {
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  if (page_bytes == 0 || page_bytes % 64) return fail("page size must be a positive multiple of 64 bytes");
  if (n_pages == 0 || n_pages >= kNone) return fail("page count must be between 1 and 2^32 - 2");
  if (n_pages > SIZE_MAX / page_bytes) return fail("pool size overflows");
  uint8_t* p = nullptr;
  try {
    p = static_cast<uint8_t*>(::operator new[](page_bytes * n_pages, std::align_val_t(64)));
    free_.assign(n_pages, 0);
    used_.assign(n_pages, 0);
  } catch (const std::bad_alloc&) {
    if (p) ::operator delete[](p, std::align_val_t(64));
    return fail("out of memory");
  }
  std::memset(p, 0, page_bytes * n_pages);  // touches every page now, so no page fault later on the hot path
  mem_.reset(p);
  base_ = p;
  page_bytes_ = page_bytes, n_pages_ = n_pages, top_ = n_pages, reserved_ = 0, high_water_ = 0, failed_ = 0;
  for (size_t i = 0; i < n_pages; ++i) free_[i] = static_cast<uint32_t>(n_pages - 1 - i);  // page 0 is handed out first
  return true;
}

uint32_t PagePool::acquire() {
  if (top_ <= reserved_) {
    ++failed_;
    return kNone;
  }
  return take();
}

uint32_t PagePool::take() {
  const uint32_t id = free_[--top_];
  used_[id] = 1;
  std::memset(data(id), 0, page_bytes_);
  if (in_use() > high_water_) high_water_ = in_use();
  return id;
}

bool PagePool::reserve(size_t n) {
  if (n == 0 || n > top_ - reserved_) {
    ++failed_;
    return false;
  }
  reserved_ += n;
  return true;
}

bool PagePool::unreserve(size_t n) {
  if (n > reserved_) return false;
  reserved_ -= n;
  return true;
}

uint32_t PagePool::acquire_reserved() {
  if (reserved_ == 0) return kNone;
  --reserved_;
  return take();
}

bool PagePool::release(uint32_t id) {
  if (id >= n_pages_ || !used_[id]) return false;
  used_[id] = 0;
  free_[top_++] = id;
  return true;
}

}  // namespace nc
