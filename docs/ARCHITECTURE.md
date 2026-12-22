# System architecture

Status: design only. Every number marked "to measure" is a question, not a claim.

## 1. Goal and non-goals

Goal: serve one small transformer to many instruments at once, with a small memory footprint per instrument and stable tail latency.

Non-goals: making money, order execution, order books, kernel bypass, GPUs on the hot path.

The core question: how little memory does each instrument need, and which past trades deserve it?

## 2. Data flow

```
 replay source ──> router ──> [SPSC queue per worker] ──> worker 1..N ──> [SPSC queue] ──> collector
 (files, or          │                                      │                                │
  synthetic          │ assigns instrument to a worker       │ conflate, encode,              │ latency and
  scale-up)          │ by fixed hash, never blocks          │ model step, signal             │ staleness stats
```

- **Replay source:** reads time-ordered trade events from files. A live feed would replace only this box.
- **Router:** one thread. Reads events, looks up which worker owns the instrument, pushes onto that worker's queue. If a queue is full it never waits (see section 8).
- **Workers:** each owns a fixed group of instruments and everything about them: cache pages, state, counters. No data is shared between workers, so no locks.
- **Collector:** one thread. Receives signals and timestamps, builds histograms. Kept off the workers' cores.

## 3. Event and token

Event (what arrives): instrument id, exchange time, price, quantity, which side was the aggressor. Exact field widths are fixed in the data-pipeline doc.

Token (what the model reads): four small categories made from an event and the previous one for the same instrument: price-change bucket, size bucket, side, time-since-last bucket. Bucket edges are computed in training and saved with the weights, so Python and C++ agree exactly.

## 4. Thread and core map (Ryzen 5 5600H, 6 cores, 12 threads)

Proposal, to validate by measurement:
- router on one core, workers on separate cores (1 to 5 of them), collector on a remaining thread
- all hot threads pinned, so the scheduler does not move them
- scaling runs use 1, 2, 3, 4, 5 workers; a 6th worker would share a core with the router and is a separate, labelled experiment

Laptop caveats: plug in, use the high-performance power plan, discard warm-up, and report the spread of repeated runs.

## 5. Memory map

- **Weights:** one read-only copy, shared by all workers. Under 100,000 numbers, so it should sit in each core's fast cache (to measure).
- **Per-instrument state:** a small struct padded to a full cache line, holding the page list, window position, last event, and counters.
- **Cache pages:** fixed-size blocks, each holding the saved notes (keys and values) for a fixed number of trades. They come from a pool owned by one worker. Pages are never allocated or freed during processing, only reused.
- **Scratch buffers:** preallocated per worker for the model's intermediate numbers.
- Allocation is allowed only at startup.

## 6. Cache design: independent, stackable axes

Each axis is one module with one job, selected at compile time (templates, not virtual calls, so the hot path has no indirection):
- **kv:** keep notes for the last N trades.
- **int8-quant:** how each value is stored (32-bit float or 8-bit integer with a scale).
- **page-pool:** how memory is handed out across instruments.
- **eviction:** which trades are kept when the window is full (most recent, or most important).
- **gqa (optional):** how many heads share one set of notes.

Rule: every combination must pass the same correctness tests against the oracle, with tolerances set per combination.

## 7. Timestamps and metrics

Four timestamps per event, taken with the timing harness:
- t0: router read the event
- t1: worker took it off the queue
- t2: model step finished
- t3: collector received the signal

Metrics: queue delay (t1 - t0), compute time (t2 - t1), total (t3 - t0), staleness (age of the newest event contained in a signal). Always reported as distributions: median, p99, p99.9, max, and the count of samples.

## 8. Overload behaviour

- Queues are bounded.
- The router never blocks. If a worker's queue is full, the event is counted and dropped, and the drop counter is part of the results.
- Conflation (when enabled): a worker that finds several waiting events for one instrument processes only the newest. Skipped events are counted.
- A run with drops is reported with its drop count, never presented as a clean run.

## 9. Determinism

- Per instrument, events are processed in order and state is isolated, so results for an instrument must be identical whether 1 or 5 workers run. This is a test.
- Conflation and drops change results by design. Those runs are compared on staleness and latency, not exactness.
- Synthetic scale-up uses fixed seeds.

## 10. Testing approach

- A deliberately simple, slow oracle for each fast piece (see reference-oracle).
- Differential tests: fast and oracle on the same random and real inputs, compared with stated tolerances.
- Mutation checks on every new test suite: break the code on purpose and confirm a test fails.
- ThreadSanitizer on every concurrent component; AddressSanitizer and Clang builds on the rest.

## 11. Measurement approach

- One timing harness for everything (see timing-harness).
- Pinned threads, warm-up discarded, repeated runs, spread reported.
- Native Windows cross-check of key results to show how much WSL2 adds.
- Honest reporting: negative results stay in.

## 12. Decisions still open

- exact instrument list and count (needs the data site check)
- CPU or the RTX 3050 for training
- fixed page size and window length (set by experiment)
- whether the optional GQA phase happens
