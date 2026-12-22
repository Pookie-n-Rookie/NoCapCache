#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "nc/mutex_queue.hpp"
#include "nc/test.hpp"

namespace {
struct Item {
  uint64_t seq, twice;
};
}  // namespace

NC_TEST(mutex_queue_fifo_full_and_empty) {
  nc::MutexQueue<Item> q(4);
  NC_CHECK_EQ(q.capacity(), size_t{4});
  Item x{};
  NC_CHECK(!q.try_pop(x));
  for (uint64_t i = 0; i < 4; ++i) NC_CHECK(q.try_push({i, 2 * i}));
  NC_CHECK(!q.try_push({9, 18}));
  NC_CHECK_EQ(q.size_approx(), size_t{4});
  for (uint64_t i = 0; i < 4; ++i) {
    NC_CHECK(q.try_pop(x));
    NC_CHECK_EQ(x.seq, i);
  }
  NC_CHECK(!q.try_pop(x));
}

NC_TEST(mutex_queue_wraps_and_rounds_capacity) {
  NC_CHECK_EQ(nc::MutexQueue<Item>(0).capacity(), size_t{2});
  NC_CHECK_EQ(nc::MutexQueue<Item>(5).capacity(), size_t{8});
  nc::MutexQueue<Item> q(4);
  Item x{};
  uint64_t in = 0, out = 0;
  for (int r = 0; r < 500; ++r) {
    const int n = 1 + r % 4;
    for (int k = 0; k < n; ++k, ++in) NC_CHECK(q.try_push({in, 2 * in}));
    for (int k = 0; k < n; ++k, ++out) {
      NC_CHECK(q.try_pop(x));
      NC_CHECK_EQ(x.seq, out);
    }
  }
}

NC_TEST(mutex_queue_two_threads_in_order) {
  nc::MutexQueue<Item> q(64);
  const uint64_t total = 300000;
  std::atomic<bool> bad{false};
  std::thread c([&] {
    Item x{};
    for (uint64_t e = 0; e < total;)
      if (q.try_pop(x)) {
        if (x.seq != e || x.twice != 2 * e) bad = true;
        ++e;
      }
  });
  for (uint64_t i = 0; i < total;)
    if (q.try_push({i, 2 * i})) ++i;
  c.join();
  NC_CHECK(!bad.load());
}

NC_TEST(mutex_queue_many_producers_lose_nothing) {
  nc::MutexQueue<Item> q(128);
  const int P = 3;
  const uint64_t each = 50000;
  std::vector<std::thread> ps;
  for (int p = 0; p < P; ++p)
    ps.emplace_back([&, p] {
      for (uint64_t i = 0; i < each;)
        if (q.try_push({static_cast<uint64_t>(p) * each + i, 0})) ++i;
    });
  std::vector<uint8_t> seen(P * each, 0);
  uint64_t got = 0;
  Item x{};
  while (got < P * each)
    if (q.try_pop(x)) {
      NC_CHECK(!seen[x.seq]);
      seen[x.seq] = 1;
      ++got;
    }
  for (auto& t : ps) t.join();
}

NC_TEST(blocking_queue_delivers_in_order_and_close_wakes_the_consumer) {
  nc::BlockingQueue<Item> q(16);
  const uint64_t total = 100000;
  std::atomic<uint64_t> got{0};
  std::atomic<bool> bad{false};
  std::thread c([&] {
    Item x{};
    uint64_t e = 0;
    while (q.pop_wait(x)) {
      if (x.seq != e || x.twice != 2 * e) bad = true;
      ++e;
    }
    got = e;
  });
  for (uint64_t i = 0; i < total;)
    if (q.try_push({i, 2 * i})) ++i;
  q.close();  // after the last push: the consumer must still receive everything that was queued
  c.join();
  NC_CHECK(!bad.load());
  NC_CHECK_EQ(got.load(), total);
}

NC_TEST(blocking_queue_sleeping_consumer_wakes_on_push) {
  nc::BlockingQueue<Item> q(4);
  std::atomic<bool> done{false};
  std::thread c([&] {
    Item x{};
    NC_CHECK(q.pop_wait(x));
    NC_CHECK_EQ(x.seq, uint64_t{42});
    done = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));  // let it go to sleep
  NC_CHECK(!done.load());
  NC_CHECK(q.try_push({42, 84}));
  c.join();
  NC_CHECK(done.load());
}

NC_TEST(blocking_queue_closed_and_empty_returns_false) {
  nc::BlockingQueue<Item> q(4);
  Item x{};
  q.close();
  NC_CHECK(!q.pop_wait(x));
}

NC_TEST(blocking_queue_close_wakes_a_consumer_that_is_already_asleep) {
  nc::BlockingQueue<Item> q(4);
  std::atomic<int> result{-1};
  std::thread c([&] {
    Item x{};
    result = q.pop_wait(x) ? 1 : 0;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(30));  // it is now waiting on an empty queue
  NC_CHECK_EQ(result.load(), -1);
  q.close();
  c.join();
  NC_CHECK_EQ(result.load(), 0);
}
