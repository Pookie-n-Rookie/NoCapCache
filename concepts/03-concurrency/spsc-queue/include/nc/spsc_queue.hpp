// A bounded single-producer single-consumer queue. One thread may call try_push, one (other) thread may call try_pop.
// No locks, no allocation after construction.
//
//   Padded  the producer's index and the consumer's index sit on separate 64-byte cache lines, and each side keeps a
//           private copy of the other side's index, refreshed only when the queue looks full (or empty). This is the
//           layout to use.
//   Packed  both indices adjacent on one cache line and re-read on every call. It exists only so the false-sharing
//           cost can be measured against the padded layout.
// Indices only ever count up (they are never reset), so "full" is tail - head == capacity and "empty" is head == tail.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <type_traits>

namespace nc {

enum class QueueLayout { Padded, Packed };

template <class T, QueueLayout L = QueueLayout::Padded>
class alignas(64) SpscQueue {
  static_assert(std::is_trivially_copyable_v<T>, "queue items are copied byte for byte");
  static constexpr bool kPadded = (L == QueueLayout::Padded);

 public:
  // The capacity is rounded up to a power of two (at least 2).
  explicit SpscQueue(size_t min_capacity) {
    size_t c = 2;
    while (c < min_capacity) c <<= 1;
    cap_ = c;
    mask_ = c - 1;
    size_t bytes = c * sizeof(T);
    bytes = (bytes + 63) / 64 * 64;
    buf_ = static_cast<T*>(std::aligned_alloc(64, bytes));
    if (!buf_) throw std::bad_alloc();
  }
  ~SpscQueue() { std::free(buf_); }
  SpscQueue(const SpscQueue&) = delete;
  SpscQueue& operator=(const SpscQueue&) = delete;

  size_t capacity() const { return cap_; }

  // Producer thread only. False if the queue is full (nothing is written).
  bool try_push(const T& v) {
    const size_t t = tail_.load(std::memory_order_relaxed);
    if constexpr (kPadded) {
      if (t - cached_head_ >= cap_) {
        cached_head_ = head_.load(std::memory_order_acquire);
        if (t - cached_head_ >= cap_) return false;
      }
    } else {
      if (t - head_.load(std::memory_order_acquire) >= cap_) return false;
    }
    buf_[t & mask_] = v;
    tail_.store(t + 1, std::memory_order_release);
    return true;
  }

  // Consumer thread only. False if the queue is empty (out is untouched).
  bool try_pop(T& out) {
    const size_t h = head_.load(std::memory_order_relaxed);
    if constexpr (kPadded) {
      if (h == cached_tail_) {
        cached_tail_ = tail_.load(std::memory_order_acquire);
        if (h == cached_tail_) return false;
      }
    } else {
      if (h == tail_.load(std::memory_order_acquire)) return false;
    }
    out = buf_[h & mask_];
    head_.store(h + 1, std::memory_order_release);
    return true;
  }

  // A snapshot from any thread; it may be stale by the time you read it.
  size_t size_approx() const { return tail_.load(std::memory_order_acquire) - head_.load(std::memory_order_acquire); }

 private:
  // Fields that never change after construction.
  T* buf_ = nullptr;
  size_t cap_ = 0;
  size_t mask_ = 0;
  // Producer side.
  alignas(kPadded ? 64 : alignof(size_t)) std::atomic<size_t> tail_{0};
  size_t cached_head_ = 0;
  // Consumer side.
  alignas(kPadded ? 64 : alignof(size_t)) std::atomic<size_t> head_{0};
  size_t cached_tail_ = 0;
};

}  // namespace nc
