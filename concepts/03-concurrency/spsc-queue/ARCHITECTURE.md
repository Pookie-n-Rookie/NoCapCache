# SPSC queue

## In plain words

A one-writer, one-reader conveyor belt between two threads. The router puts trades on it and one worker takes them off, and neither ever waits for a lock. If the belt is full the router is told so and decides what to do.

Connects to: Carries trades from the router to every worker (sharding-pinning). The false-sharing experiment uses its two layouts.

Status: done. Code: `include/nc/spsc_queue.hpp` (header only), tests in `tests/spsc_tests.cpp`.

## Purpose

Hand fixed-size items from one thread to another with no locks, no allocation after start, and strict first-in first-out order.

## Diagram

```mermaid
sequenceDiagram
  participant P as Producer thread
  participant R as Ring buffer
  participant C as Consumer thread
  P->>R: write the item into the next slot
  P->>R: publish by moving the tail index (release)
  C->>R: read the tail index (acquire)
  C->>R: read the item from its slot
  C->>R: free the slot by moving the head index (release)
  Note over P,C: Exactly one writer and one reader.<br/>Each index lives on its own cache line.<br/>No locks, no waiting.
```

## Interfaces

`nc::SpscQueue<T, Layout>(min_capacity)`. `try_push(item)` (producer thread only) returns false when full and writes nothing. `try_pop(item)` (consumer thread only) returns false when empty and leaves the item untouched. `size_approx()` may be called from anywhere and may be stale. `T` must be trivially copyable. Capacity is rounded up to a power of two (at least 2), so an index is turned into a slot with a bit mask.

Two layouts:
- `Padded` (the one to use): the tail index and the head index each get a 64-byte cache line, and each side keeps a private copy of the other side's index, refreshed only when the queue looks full (or empty).
- `Packed`: both indices on the same cache line and re-read on every call. It exists only so the cost of sharing a line can be measured.

## Data layout and memory

Indices only count up and are never reset, so full is `tail - head == capacity` and empty is `head == tail`. The ring is one 64-byte-aligned block allocated once. The padded queue object is 192 bytes (constants, producer line, consumer line); the packed one fits in one line.

## Threading model

Exactly one producer thread and one consumer thread. The producer's store to the tail uses release ordering and the consumer's load of it uses acquire, so an item is fully written before the consumer can see it. The same pair guards the head, so a slot is fully read before the producer can reuse it.

## How it is tested (oracle, differential checks, mutation checks)

10 cases, run on both layouts where it makes sense: first-in first-out order with the exact full and empty edges (a refused push overwrites nothing); wrap-around over thousands of rounds of one to four items; capacity rounding; a failed push or pop changes nothing; the padded object spans three cache lines, the packed one is a single line, both aligned to 64 bytes; and three two-thread stress tests (2,000,000 items each way, and 300,000 through a two-slot queue that makes the threads meet at the full and empty edges constantly) that check every item arrives in order, intact (each carries a value and its double, so a torn read shows), and that the sum matches.

ThreadSanitizer: clean on all 10 cases. It is also the check that catches wrong memory ordering, which an x86 processor would hide at run time.

Mutation check: 17 deliberate bugs in the queue (off-by-one at full, wrong slot on push or pop, wrong mask, wrong capacity rounding, release or acquire weakened to relaxed in six places, cached index never refreshed, padding removed on either side, alignment removed). All 17 were caught, by the tests or by ThreadSanitizer. The first run missed one (removing the class alignment), because the padded members were aligned anyway; a check that the packed layout is also 64-byte aligned now catches it.

## Expected result and what would count as a surprise

Expected: far faster than the model (one trade takes microseconds), so never the bottleneck, and the padded layout at least as fast as the packed one. A surprise would be the packed one winning clearly.

## Measured result

Two cores (cpu 2 and 4), 20 million 8-byte items, 7 repetitions: padded 36.8 million items per second (range 36.3 to 46.3), packed 32.1 (range 29.5 to 41.5). The padded median is 15% higher but the two ranges overlap, so this is weak evidence, not a clear win. Either queue moves about 150 times more items per second than the engine can process (0.25 million trades per second per worker), so the queue is not what limits the system. The much larger false-sharing effect is in the separate counter experiment (false-sharing document).
