#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "nc/spsc_queue.hpp"
#include "nc/test.hpp"

namespace {

struct Item {
  uint64_t seq;
  uint64_t twice;  // 2 * seq: a torn or stale read shows up as a mismatch
};

template <class Q>
void fifo_and_limits() {
  Q q(8);
  NC_CHECK_EQ(q.capacity(), size_t{8});
  Item x{};
  NC_CHECK(!q.try_pop(x));
  for (uint64_t i = 0; i < 8; ++i) NC_CHECK(q.try_push({i, 2 * i}));
  NC_CHECK(!q.try_push({99, 198}));  // full: refused, and nothing was overwritten
  NC_CHECK_EQ(q.size_approx(), size_t{8});
  for (uint64_t i = 0; i < 8; ++i) {
    NC_CHECK(q.try_pop(x));
    NC_CHECK_EQ(x.seq, i);
    NC_CHECK_EQ(x.twice, 2 * i);
  }
  NC_CHECK(!q.try_pop(x));
  NC_CHECK_EQ(q.size_approx(), size_t{0});
}

template <class Q>
void wraps_around_many_times() {
  Q q(4);
  Item x{};
  uint64_t next_in = 0, next_out = 0;
  for (int round = 0; round < 1000; ++round) {
    const int n = 1 + round % 4;  // 1..4 items per round, so full and partly full states both wrap
    for (int k = 0; k < n; ++k, ++next_in) NC_CHECK(q.try_push({next_in, 2 * next_in}));
    for (int k = 0; k < n; ++k, ++next_out) {
      NC_CHECK(q.try_pop(x));
      NC_CHECK_EQ(x.seq, next_out);
    }
  }
}

template <class Q>
void two_threads_in_order(uint64_t total) {
  Q q(64);
  std::atomic<bool> bad{false};
  uint64_t sum = 0;
  std::thread consumer([&] {
    Item x{};
    uint64_t expect = 0;
    while (expect < total) {
      if (!q.try_pop(x)) continue;
      if (x.seq != expect || x.twice != 2 * expect) bad = true;
      sum += x.seq;
      ++expect;
    }
  });
  for (uint64_t i = 0; i < total;) {
    if (q.try_push({i, 2 * i})) ++i;
  }
  consumer.join();
  NC_CHECK(!bad.load());
  NC_CHECK_EQ(sum, total * (total - 1) / 2);
}

}  // namespace

NC_TEST(padded_fifo_full_and_empty) { fifo_and_limits<nc::SpscQueue<Item>>(); }
NC_TEST(packed_fifo_full_and_empty) { fifo_and_limits<nc::SpscQueue<Item, nc::QueueLayout::Packed>>(); }
NC_TEST(padded_wraps_around) { wraps_around_many_times<nc::SpscQueue<Item>>(); }
NC_TEST(packed_wraps_around) { wraps_around_many_times<nc::SpscQueue<Item, nc::QueueLayout::Packed>>(); }

NC_TEST(capacity_rounds_up_to_a_power_of_two) {
  NC_CHECK_EQ(nc::SpscQueue<Item>(0).capacity(), size_t{2});
  NC_CHECK_EQ(nc::SpscQueue<Item>(1).capacity(), size_t{2});
  NC_CHECK_EQ(nc::SpscQueue<Item>(5).capacity(), size_t{8});
  NC_CHECK_EQ(nc::SpscQueue<Item>(8).capacity(), size_t{8});
  NC_CHECK_EQ(nc::SpscQueue<Item>(9).capacity(), size_t{16});
}

NC_TEST(a_failed_push_or_pop_changes_nothing) {
  nc::SpscQueue<Item> q(2);
  Item x{7, 7};
  NC_CHECK(!q.try_pop(x));
  NC_CHECK_EQ(x.seq, uint64_t{7});
  NC_CHECK(q.try_push({1, 2}));
  NC_CHECK(q.try_push({2, 4}));
  NC_CHECK(!q.try_push({3, 6}));
  NC_CHECK(q.try_pop(x));
  NC_CHECK_EQ(x.seq, uint64_t{1});
  NC_CHECK(q.try_pop(x));
  NC_CHECK_EQ(x.seq, uint64_t{2});
}

NC_TEST(queue_is_cache_line_aligned_and_padded) {
  NC_CHECK_EQ(alignof(nc::SpscQueue<Item>), size_t{64});
  NC_CHECK_EQ(alignof(nc::SpscQueue<Item, nc::QueueLayout::Packed>), size_t{64});
  NC_CHECK(sizeof(nc::SpscQueue<Item>) >= 192);                                    // three separate lines
  NC_CHECK(sizeof(nc::SpscQueue<Item, nc::QueueLayout::Packed>) <= 64);            // the packed one is one line
}

NC_TEST(padded_two_threads_deliver_everything_in_order) { two_threads_in_order<nc::SpscQueue<Item>>(2000000); }
NC_TEST(packed_two_threads_deliver_everything_in_order) { two_threads_in_order<nc::SpscQueue<Item, nc::QueueLayout::Packed>>(2000000); }

NC_TEST(a_tiny_queue_under_two_threads) {
  // Capacity 2 forces the producer and consumer to meet at the full and empty edges all the time.
  nc::SpscQueue<Item> q(2);
  const uint64_t total = 300000;
  std::atomic<bool> bad{false};
  std::thread consumer([&] {
    Item x{};
    for (uint64_t e = 0; e < total;) {
      if (q.try_pop(x)) {
        if (x.seq != e || x.twice != 2 * e) bad = true;
        ++e;
      }
    }
  });
  for (uint64_t i = 0; i < total;) {
    if (q.try_push({i, 2 * i})) ++i;
  }
  consumer.join();
  NC_CHECK(!bad.load());
}
