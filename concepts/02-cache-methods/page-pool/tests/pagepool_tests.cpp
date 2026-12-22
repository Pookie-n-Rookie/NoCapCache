#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <set>

#include "nc/page_pool.hpp"
#include "nc/test.hpp"

using namespace nc;

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
static std::atomic<size_t> g_allocations{0};
void* operator new(std::size_t n) {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

NC_TEST(init_validates_its_arguments) {
  PagePool p;
  std::string err;
  NC_CHECK(!p.init(0, 4, &err));
  NC_CHECK(!p.init(100, 4, &err));   // not a multiple of 64
  NC_CHECK(!p.init(64, 0, &err));
  NC_CHECK(!p.init(64, PagePool::kNone, &err));
  NC_CHECK(!p.init(size_t{1} << 62, 8, &err));  // 8 pages of 2^62 bytes overflow size_t
  NC_CHECK(!err.empty());
  NC_CHECK(p.init(64, 4, &err));
  NC_CHECK_EQ(p.capacity(), 4u);
  NC_CHECK_EQ(p.free_pages(), 4u);
  NC_CHECK_EQ(p.in_use(), 0u);
  NC_CHECK_EQ(p.page_bytes(), 64u);
  NC_CHECK_EQ(p.bytes_total(), 256u);
}

NC_TEST(a_failed_init_leaves_a_working_pool_alone) {
  PagePool p;
  NC_CHECK(p.init(128, 3, nullptr));
  const uint32_t a = p.acquire();
  NC_CHECK(!p.init(100, 3, nullptr));
  NC_CHECK_EQ(p.capacity(), 3u);
  NC_CHECK_EQ(p.in_use(), 1u);
  NC_CHECK(p.release(a));
}

NC_TEST(pages_are_aligned_distinct_and_do_not_overlap) {
  PagePool p;
  NC_CHECK(p.init(192, 10, nullptr));
  std::set<uint32_t> ids;
  for (int i = 0; i < 10; ++i) {
    const uint32_t id = p.acquire();
    NC_CHECK(id != PagePool::kNone);
    NC_CHECK(ids.insert(id).second);
    NC_CHECK_EQ(reinterpret_cast<uintptr_t>(p.data(id)) % 64, 0u);
    std::memset(p.data(id), static_cast<int>(id) + 1, p.page_bytes());  // fill the whole page with its own marker
  }
  for (uint32_t id : ids)
    for (size_t b = 0; b < p.page_bytes(); ++b) NC_CHECK_EQ(static_cast<int>(p.data(id)[b]), static_cast<int>(id) + 1);
}

NC_TEST(pages_come_back_zeroed) {
  PagePool p;
  NC_CHECK(p.init(256, 2, nullptr));
  uint32_t a = p.acquire();
  std::memset(p.data(a), 0xAB, p.page_bytes());
  NC_CHECK(p.release(a));
  const uint32_t b = p.acquire();
  NC_CHECK_EQ(b, a);  // last in, first out
  for (size_t i = 0; i < p.page_bytes(); ++i) NC_CHECK_EQ(static_cast<int>(p.data(b)[i]), 0);
}

NC_TEST(exhaustion_is_reported_and_counted_not_fatal) {
  PagePool p;
  NC_CHECK(p.init(64, 3, nullptr));
  uint32_t ids[3];
  for (auto& i : ids) i = p.acquire();
  NC_CHECK_EQ(p.in_use(), 3u);
  NC_CHECK_EQ(p.free_pages(), 0u);
  NC_CHECK_EQ(p.acquire(), PagePool::kNone);
  NC_CHECK_EQ(p.acquire(), PagePool::kNone);
  NC_CHECK_EQ(p.failed_acquires(), 2u);
  NC_CHECK_EQ(p.in_use(), 3u);  // a failed acquire changes nothing else
  NC_CHECK(p.release(ids[1]));
  NC_CHECK_EQ(p.acquire(), ids[1]);
  NC_CHECK_EQ(p.failed_acquires(), 2u);
}

NC_TEST(release_rejects_bad_ids_and_double_release) {
  PagePool p;
  NC_CHECK(p.init(64, 4, nullptr));
  const uint32_t a = p.acquire();
  NC_CHECK(!p.release(4));
  NC_CHECK(!p.release(PagePool::kNone));
  NC_CHECK(!p.release(3));  // never handed out
  NC_CHECK(p.release(a));
  NC_CHECK(!p.release(a));  // already free
  NC_CHECK_EQ(p.free_pages(), 4u);  // none of the refusals changed the free count
  NC_CHECK_EQ(p.in_use(), 0u);
}

NC_TEST(init_again_starts_from_clean_counters) {
  PagePool p;
  NC_CHECK(p.init(64, 2, nullptr));
  const uint32_t a = p.acquire();
  p.acquire();
  p.acquire();  // the third one fails
  NC_CHECK(p.release(a));
  NC_CHECK(p.reserve(1));  // a promise is outstanding when the pool is set up again
  NC_CHECK_EQ(p.high_water(), 2u);
  NC_CHECK_EQ(p.failed_acquires(), 1u);
  NC_CHECK(p.init(128, 5, nullptr));
  NC_CHECK_EQ(p.reserved(), 0u);
  NC_CHECK_EQ(p.high_water(), 0u);
  NC_CHECK_EQ(p.failed_acquires(), 0u);
  NC_CHECK_EQ(p.in_use(), 0u);
  NC_CHECK_EQ(p.capacity(), 5u);
}

NC_TEST(high_water_tracks_the_peak) {
  PagePool p;
  NC_CHECK(p.init(64, 8, nullptr));
  uint32_t ids[5];
  for (auto& i : ids) i = p.acquire();
  for (auto i : ids) p.release(i);
  NC_CHECK_EQ(p.in_use(), 0u);
  NC_CHECK_EQ(p.high_water(), 5u);
  const uint32_t a = p.acquire();
  NC_CHECK_EQ(p.high_water(), 5u);
  p.release(a);
}

NC_TEST(random_use_matches_a_simple_model) {
  PagePool p;
  const size_t N = 64;
  NC_CHECK(p.init(64, N, nullptr));
  std::mt19937 rng(3);
  std::set<uint32_t> held;
  size_t fails = 0;
  for (int step = 0; step < 20000; ++step) {
    if (rng() % 2) {
      const uint32_t id = p.acquire();
      if (id == PagePool::kNone) {
        ++fails;
        NC_CHECK_EQ(held.size(), N);
      } else {
        NC_CHECK(held.insert(id).second);  // never hands out a page that is already out
      }
    } else if (!held.empty()) {
      auto it = held.begin();
      std::advance(it, rng() % held.size());
      NC_CHECK(p.release(*it));
      held.erase(it);
    }
    NC_CHECK_EQ(p.in_use(), held.size());
    NC_CHECK_EQ(p.free_pages(), N - held.size());
  }
  NC_CHECK_EQ(p.failed_acquires(), fails);
  NC_CHECK(fails > 0);  // the run did hit exhaustion
}

NC_TEST(reserve_is_all_or_nothing_and_keeps_pages_from_others) {
  PagePool p;
  NC_CHECK(p.init(64, 6, nullptr));
  NC_CHECK(!p.reserve(0));
  NC_CHECK(!p.reserve(7));  // more than exist
  NC_CHECK_EQ(p.reserved(), 0u);
  NC_CHECK(p.reserve(4));
  NC_CHECK_EQ(p.reserved(), 4u);
  NC_CHECK_EQ(p.available(), 2u);
  NC_CHECK_EQ(p.free_pages(), 6u);  // promised pages are still on the free list
  NC_CHECK(!p.reserve(3));          // only 2 are unpromised: nothing is promised at all
  NC_CHECK_EQ(p.reserved(), 4u);
  const uint32_t a = p.acquire(), b = p.acquire();
  NC_CHECK(a != PagePool::kNone && b != PagePool::kNone);
  NC_CHECK_EQ(p.acquire(), PagePool::kNone);  // the other 4 belong to the promise
  NC_CHECK(!p.reserve(1));
  uint32_t r[4];
  for (auto& x : r) {
    x = p.acquire_reserved();
    NC_CHECK(x != PagePool::kNone);
  }
  NC_CHECK_EQ(p.reserved(), 0u);
  NC_CHECK_EQ(p.in_use(), 6u);
  NC_CHECK_EQ(p.acquire_reserved(), PagePool::kNone);  // nothing promised any more
  NC_CHECK_EQ(p.in_use(), 6u);
  p.release(a);
  NC_CHECK_EQ(p.available(), 1u);
  NC_CHECK(p.reserve(1));
  NC_CHECK_EQ(p.acquire(), PagePool::kNone);
}

NC_TEST(unreserve_gives_back_only_what_was_promised) {
  PagePool p;
  NC_CHECK(p.init(64, 8, nullptr));
  NC_CHECK(p.reserve(5));
  NC_CHECK(!p.unreserve(6));
  NC_CHECK_EQ(p.reserved(), 5u);
  NC_CHECK(p.unreserve(2));
  NC_CHECK_EQ(p.reserved(), 3u);
  NC_CHECK_EQ(p.available(), 5u);
  NC_CHECK(p.unreserve(3));
  NC_CHECK_EQ(p.reserved(), 0u);
  NC_CHECK(p.unreserve(0));
}

NC_TEST(a_refused_reservation_is_counted_as_a_failure) {
  PagePool p;
  NC_CHECK(p.init(64, 3, nullptr));
  NC_CHECK(!p.reserve(4));
  NC_CHECK_EQ(p.failed_acquires(), 1u);
  NC_CHECK(p.reserve(3));
  NC_CHECK_EQ(p.acquire(), PagePool::kNone);
  NC_CHECK_EQ(p.failed_acquires(), 2u);
}

NC_TEST(reserved_use_matches_a_simple_model) {
  PagePool p;
  const size_t N = 40;
  NC_CHECK(p.init(64, N, nullptr));
  std::mt19937 rng(9);
  std::vector<uint32_t> held;
  size_t reserved = 0;
  for (int step = 0; step < 20000; ++step) {
    switch (rng() % 5) {
      case 0: {
        const size_t n = 1 + rng() % 6;
        const bool ok = p.reserve(n);
        NC_CHECK_EQ(ok, n <= N - held.size() - reserved);
        if (ok) reserved += n;
        break;
      }
      case 1:
        if (reserved) {
          const uint32_t id = p.acquire_reserved();
          NC_CHECK(id != PagePool::kNone);
          held.push_back(id), --reserved;
        } else {
          NC_CHECK_EQ(p.acquire_reserved(), PagePool::kNone);
        }
        break;
      case 2: {
        const uint32_t id = p.acquire();
        NC_CHECK_EQ(id != PagePool::kNone, held.size() + reserved < N);
        if (id != PagePool::kNone) held.push_back(id);
        break;
      }
      case 3:
        if (!held.empty()) {
          const size_t k = rng() % held.size();
          NC_CHECK(p.release(held[k]));
          held.erase(held.begin() + static_cast<long>(k));
        }
        break;
      default:
        if (reserved) {
          const size_t n = 1 + rng() % reserved;
          NC_CHECK(p.unreserve(n));
          reserved -= n;
        }
    }
    NC_CHECK_EQ(p.reserved(), reserved);
    NC_CHECK_EQ(p.in_use(), held.size());
    NC_CHECK_EQ(p.available(), N - held.size() - reserved);
  }
}

NC_TEST(acquire_and_release_allocate_nothing) {
  PagePool p;
  NC_CHECK(p.init(256, 32, nullptr));
  const size_t before = g_allocations.load();
  for (int r = 0; r < 100; ++r) {
    uint32_t ids[32];
    for (auto& i : ids) i = p.acquire();
    p.acquire();  // fails
    for (auto i : ids) p.release(i);
    p.release(0);  // refused
    p.reserve(4);
    p.release(p.acquire_reserved());
    p.unreserve(3);
    p.reserve(100);
    p.release(p.acquire());
  }
  NC_CHECK_EQ(g_allocations.load() - before, 0u);
}

