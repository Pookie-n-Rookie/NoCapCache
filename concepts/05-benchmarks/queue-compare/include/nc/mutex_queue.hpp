// The ordinary alternatives to the lock-free queue, with the same try_push / try_pop interface so one benchmark can
// drive all of them. They exist for comparison only.
//
//   MutexQueue     a ring buffer behind a std::mutex. The consumer polls (try_pop) like the lock-free consumer does.
//   BlockingQueue  the same plus a condition variable: pop_wait() sleeps until an item arrives, so an idle consumer uses
//                  no cpu, but waking it costs time.
// Both accept any number of producers and consumers.
#pragma once
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <vector>

namespace nc {

template <class T>
class MutexQueue {
 public:
  explicit MutexQueue(size_t min_capacity) {
    size_t c = 2;
    while (c < min_capacity) c <<= 1;
    buf_.resize(c);
    mask_ = c - 1;
  }
  size_t capacity() const { return buf_.size(); }

  bool try_push(const T& v) {
    std::lock_guard<std::mutex> g(m_);
    if (tail_ - head_ >= buf_.size()) return false;
    buf_[tail_ & mask_] = v;
    ++tail_;
    return true;
  }
  bool try_pop(T& out) {
    std::lock_guard<std::mutex> g(m_);
    if (head_ == tail_) return false;
    out = buf_[head_ & mask_];
    ++head_;
    return true;
  }
  size_t size_approx() const {
    std::lock_guard<std::mutex> g(m_);
    return tail_ - head_;
  }

 protected:
  mutable std::mutex m_;
  std::vector<T> buf_;
  size_t mask_ = 0, head_ = 0, tail_ = 0;
};

template <class T>
class BlockingQueue : public MutexQueue<T> {
 public:
  explicit BlockingQueue(size_t min_capacity) : MutexQueue<T>(min_capacity) {}

  bool try_push(const T& v) {
    {
      std::lock_guard<std::mutex> g(this->m_);
      if (this->tail_ - this->head_ >= this->buf_.size()) return false;
      this->buf_[this->tail_ & this->mask_] = v;
      ++this->tail_;
    }
    cv_.notify_one();
    return true;
  }
  // Waits until an item is available or close() has been called and the queue is empty. False means closed and empty.
  bool pop_wait(T& out) {
    std::unique_lock<std::mutex> g(this->m_);
    cv_.wait(g, [&] { return this->head_ != this->tail_ || closed_; });
    if (this->head_ == this->tail_) return false;
    out = this->buf_[this->head_ & this->mask_];
    ++this->head_;
    return true;
  }
  void close() {
    {
      std::lock_guard<std::mutex> g(this->m_);
      closed_ = true;
    }
    cv_.notify_all();
  }

 private:
  std::condition_variable cv_;
  bool closed_ = false;
};

}  // namespace nc
