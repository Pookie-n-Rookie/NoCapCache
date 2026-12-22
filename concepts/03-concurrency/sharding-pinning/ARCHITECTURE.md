# Sharding and core pinning

## In plain words

Each worker thread owns a fixed group of instruments: it holds their notes (caches) and is the only one who ever touches them, so no locks are needed. One router thread looks at each incoming trade, finds the instrument's owner and drops the trade on that worker's conveyor belt. Each worker is pinned to its own processor core so the operating system never moves it.

Connects to: Uses the spsc-queue (one belt per worker) and the engine with its caches. The core-scaling benchmark measures it.

Status: done. Code: `include/nc/shard_server.hpp`, `include/nc/conflate.hpp`, `src/shard_server.cpp`, tests in `tests/shard_tests.cpp`. The optional conflation mode (skipping stale trades during bursts) is described in the conflation document.

## Purpose

Serve many instruments on several cores with exact per-instrument order, no shared mutable state, and no locks on the hot path, and find out how well that scales.

## Diagram

```mermaid
flowchart LR
  E["Trade: instrument id + token"] --> R["Router thread<br/>pinned to its own core"]
  R --> H{"Owner of this id<br/>(fixed table)"}
  H --> Q1["SPSC queue 1"] --> W1["Worker 1<br/>pinned to core A<br/>own engine + caches"]
  H --> Q2["SPSC queue 2"] --> W2["Worker 2<br/>pinned to core B<br/>own engine + caches"]
  H --> Q3["SPSC queue 3"] --> W3["Worker 3<br/>pinned to core C<br/>own engine + caches"]
  W1 --> S1[("its instruments'<br/>caches and statistics")]
  W2 --> S2[("its instruments'<br/>caches and statistics")]
  W3 --> S3[("its instruments'<br/>caches and statistics")]
```

An instrument always goes to the same worker, so its trades stay in order and its notes stay in that core's cache. Nothing is shared, so nothing needs a lock.

## Interfaces

`nc::ShardServer` (`BasicShardServer<QueueLayout>`): `start(weights, config, &error)` builds every worker (engine and one cache per owned instrument), starts the threads and returns when all are ready or one has failed with an error. `submit(event)` (router thread only) returns false if the owner's queue is full. `finish()` stops, lets every worker drain its queue and joins. After that: `stats(worker)` (trades processed, step time and end-to-end time histograms, the cpu it ran on), `last_output(instrument, out)`, `owner_of`, `instruments_of`.

`ServerConfig`: workers, instruments, queue capacity, cache format and budget, cpus to pin to, whether to time each step, and the assignment rule:
- `Hash`: a fixed hash of the instrument number. Needs no knowledge of load.
- `RoundRobin`: instrument number modulo workers.
- `Balanced`: heaviest instruments first, each to the least loaded worker, from an expected-load list. This needs the load in advance (here: the real per-instrument trade counts of the test day).

`TradeEvent` is 16 bytes: instrument, token, and a timestamp that end-to-end latency is measured from.

## Data layout and memory

Each worker owns its own engine (scratch memory) and flat caches for exactly its instruments, allocated before any trade arrives; the hot path does not allocate. The latest output of each instrument is stored in the owning worker, not in one shared array, so two workers never write to neighbouring memory. Per-worker statistics are aligned to 64 bytes for the same reason.

## Threading model

One router plus W workers. The router is the only thread that submits (the queues have a single producer). A worker spins on its queue (with a pause instruction when empty) and does nothing else; it reads the done flag before each look at the queue, so when the flag was already set an empty queue is empty for good, and no last trade can be lost. Pinning uses the existing `pin_to_core`. On this machine (6 physical cores, 2 threads each; cpu numbers come in sibling pairs) the router runs on cpu 0 and workers on cpus 2, 4, 6, 8 and 10, one per physical core.

## How it is tested (oracle, differential checks, mutation checks)

35 cases (`tests/shard_tests.cpp`; 10 are for conflation, see the conflation document, and 8 for the metrics stream, see the showcase document). The first 17:
- Assignment: the hash is fixed, in range and roughly even; round robin is exact; balanced spreads three heavy instruments over three workers and keeps the load within a limit; on a Zipf load balanced is never worse than hash or round robin.
- Bad configurations (no workers, no instruments, too few cpus, balanced without load list, an unservable model) are refused with an error, and an engine failure inside a worker comes back as an error instead of a hang.
- The oracle: a stream of 6,000 random trades over 23 instruments (one of them three times busier) is run once through a single ordinary engine and once through the sharded server, with 1, 3, 4 and 5 workers, three assignment rules, fp32, int8 per head and int8 per trade with a 48-trade budget, and queues of 4,096 and of 2 slots. Every instrument's last output must match bit for bit, and each worker's processed count must equal the number of trades it owns. Because any reordering changes the output, this also proves per-instrument order.
- Workers really run on the cpu they were given; timing can be switched off; end-to-end time is measured from the event timestamp (an event due 5 ms ago shows at least 5 ms) and includes the step; finish is safe to call twice and the destructor cleans up; an instrument that never got a trade reports nothing; and 150 start, push four trades, finish cycles lose nothing.

ThreadSanitizer: clean on all 17 cases.

Mutation check (17 deliberate bugs in the server and the assignment rules): the first run caught 16. The survivor was the extra drain after the done flag, which guards a race only a few nanoseconds wide and cannot be hit on demand. I removed the race by construction (read the flag before the queue instead of after) rather than testing it, and reran the full tests and ThreadSanitizer on the new loop. I did not rerun the complete mutation check on the new loop; the other 16 mutants do not touch those lines.

## Expected result and what would count as a surprise

Expected: more workers give more trades per second, less than linearly. Hashing 184 instruments over 5 workers cannot be perfectly even, and real trade counts are very skewed (the busiest instrument has 15.9% of all trades), so a balanced assignment should beat hash. A hard limit applies: one instrument's trades must stay in order, so it cannot be split across workers; with the busiest instrument at 15.9% of the load, sharding alone cannot give more than about 6.3 times one worker. A surprise would be balanced assignment making no difference.

## Measured result

See the core-scaling document for the full numbers. In short, on 5 workers: hash assignment 2.7 to 2.9 times one worker, round robin 2.3 to 2.5 times, balanced 3.5 to 4.5 times; the load imbalance (busiest worker's share against the average) is 1.67 for hash, 1.75 for round robin and 1.00 for balanced. Assigning by known load is worth more than anything else tried here.

Limits: balanced assignment needs the load in advance, and real load drifts during a day, so a real system would need to rebalance occasionally (moving an instrument means moving its cache); that is not built. Only one assignment is fixed for the whole run.
