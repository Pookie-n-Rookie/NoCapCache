# Queue comparison

## In plain words

The lock-free conveyor-belt queue against ordinary locked queues, first moving items as fast as possible and then under sudden rushes. The honest question is whether the lock-free queue is worth its complexity for this system.

Connects to: Tests spsc-queue.

Status: done. Code: `include/nc/mutex_queue.hpp`, `tests/mutex_queue_tests.cpp` (8 cases), `bench/queue_bench.cpp`. Raw numbers: `queue_results.csv`.

## Purpose

Compare three queues with one producer and one consumer thread: the lock-free SPSC queue, a ring behind a `std::mutex` (consumer polls), and the same ring with a condition variable (consumer sleeps when idle). Measure throughput, and latency and drops under bursts.

## Diagram

```mermaid
flowchart LR
  LG["Same load generator<br/>steady rate plus a rush every 10 ms"] --> A["SPSC queue<br/>(lock-free)"]
  LG --> B["Mutex queue<br/>(consumer polls)"]
  LG --> C["Blocking queue<br/>(mutex + condition variable)"]
  A --> M["Latency from due time to finished work,<br/>drops, throughput"]
  B --> M
  C --> M
  M --> CMP["Side by side, with the consumer doing<br/>no work and then 3 microseconds of work per item"]
```

## Interfaces

`MutexQueue<T>` and `BlockingQueue<T>` have the same `try_push` / `try_pop` as the lock-free queue (so one benchmark drives all three); `BlockingQueue` adds `pop_wait` (sleep until an item or close) and `close`. Both allow any number of threads, which the lock-free one does not. `queue_bench [--reps 5] [--seconds 2] [--cap 4096] [--work-ns 0,3000] [--base-rate 50000] [--burst 2000] [--period-ms 10] [--csv FILE]`.

## Data layout and memory

All three use a power-of-two ring of 16-byte items (a due time and a sequence number); the locked ones keep the indices and the lock together.

## Threading model

One producer pinned to cpu 2 and one consumer on cpu 4 (different physical cores). Test 1: the producer pushes 10 million items as fast as it can, the consumer does nothing with them. Test 2: items are due on a schedule: a steady 50,000 per second plus, every 10 ms, 2,000 items all due at the same instant (mean 250,000 per second). The consumer spends a fixed time per item (0 or 3,000 ns, a busy wait standing in for the model step). An item's latency runs from the instant it was due to the end of its work; if the queue is full at that instant the item is dropped and counted. Each case runs 5 times; tables give the median.

## How it is tested (oracle, differential checks, mutation checks)

8 cases: first-in first-out order, full and empty edges, wrap-around, capacity rounding; a two-thread order stress; three producers losing nothing; the blocking queue delivering everything in order when closed right after the last push; a sleeping consumer waking on push; a sleeping consumer waking on close; a closed empty queue returning false. The CMake test has a 60-second timeout, because a lost wake-up shows up as a hang. ThreadSanitizer, ASan, UBSan and Clang 18 are clean on all of them.

Mutation check: 9 deliberate bugs in the two queues (wrong full test, wrong slot on push or pop, wrong empty test, no notify on push, no notify on close, wait ignoring close, wrong slot in the blocking pop, wrong full test in the blocking push). The first run caught 8; the survivor (close not waking a consumer that is already asleep) exposed a missing test, which I added, and the mutant is now caught.

## Expected result and what would count as a surprise

Expected: the lock-free queue moves items several times faster and has a much better tail when the consumer is quick. A surprise would be no difference once the consumer does real work, because then the queue is not the bottleneck.

## Measured result

Throughput, million items per second (median of 5, min to max): SPSC 95.7 (92.1 to 114.7), mutex 11.3 (11.3 to 11.5), blocking 12.4 (12.3 to 12.4). The lock-free queue is 7.7 to 8.5 times faster.

Bursts, consumer doing no work (latency in microseconds, median of 5 runs; p99 min to max):

| Queue | p50 | p99 | p99.9 | p99 min to max | Dropped |
|---|---|---|---|---|---|
| SPSC | 24.1 | 68.4 | 114.2 | 60.7 to 91.3 | 0% |
| Mutex | 101.8 | 225.8 | 426.5 | 214.8 to 244.7 | 0% |
| Blocking | 104.8 | 236.8 | 287.0 | 225.4 to 239.5 | 0% |

The lock-free queue has about a quarter of the median latency and a third of the 99th percentile, and the ranges of the 5 runs do not overlap.

Bursts, consumer spending 3,000 ns per item (about the real model step): SPSC p50 2,986 / p99 6,238 µs, mutex 2,972 / 6,205 µs, blocking 3,004 / 6,255 µs. There is no difference. Draining a burst of 2,000 items takes 6 ms, so every item waits behind the work ahead of it and the cost of the queue disappears in that wait.

So: the lock-free queue is 8 times faster in raw speed, but at the step time of this model (3 to 5 µs) and the burst sizes tried here a plain locked queue gives the same latency. A lock-free queue pays off when the work per item is under a few microseconds, or when the consumer must sleep and wake (the blocking one is as slow as the polling mutex one here because the consumer never sleeps long during bursts; I did not measure wake-up latency from a long idle). I kept the lock-free queue because it costs nothing here, but this benchmark does not justify it on latency for the present model.

Limits: one producer and one consumer only; one burst shape; the work is a busy wait and not the real engine; a laptop with timing noise (p99 ranges shown); the blocking queue's wake-up from a deep sleep was not measured.
