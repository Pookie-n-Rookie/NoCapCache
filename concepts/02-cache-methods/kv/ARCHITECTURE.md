# KV cache

## In plain words

Each instrument keeps notes on its last 128 trades, so a new trade needs a quick update instead of re-reading everything. The baseline technique.

Connects to: Base for int8, page pool, eviction and gqa.

Status: done. Code: `KvCache` and `Engine::step` in `concepts/01-model/transformer` (`include/nc/engine.hpp`, `src/engine_avx2.cpp`).

## Purpose

Make one new trade cost one trade of work. Each layer keeps the keys and values of the last 128 trades; a new trade computes only its own, appends them, and attends over what is stored.

## Diagram

```mermaid
flowchart TD
  N["New trade token"] --> KV["Compute its key and value<br/>only for this one trade"]
  KV --> RB
  subgraph RB["Ring buffer for this instrument, last N trades"]
    S1["oldest"] --- S2["..."] --- S3["newest"]
  end
  N --> Q["Compute its query"]
  Q --> ATT["Attention over all<br/>cached keys and values"]
  RB --> ATT
  ATT --> OUT["Layer output"]
```

Without the cache, every new trade would recompute keys and values for all N trades. With it, only the new one is computed. The output must be identical, and that is a test.

## Interfaces

`Engine::make_cache(KvCache&)` allocates the cache once. `Engine::step(cache, token, out)` feeds one trade and writes the two model outputs. It refuses (and leaves the cache untouched) an unknown token value, a null output, a cache made by another engine, or a CPU without AVX2. `cache.bytes()`, `cache.tokens_seen()` and `cache.reset()` complete the interface. One `KvCache` belongs to one instrument; the `Engine` holds the shared weights and scratch, so one engine can serve many caches, one thread at a time.

## Data layout and memory

Per layer: keys stored transposed, `[value index][slot]`, so one query value scores 8 trades at once; values stored `[slot][value index]`. Trade number p lives in slot `p % cap`, where `cap` is the window rounded up to a multiple of 8 (128 here). Because chunks of 8 start on multiples of 8 and `cap` is a multiple of 8, a chunk never wraps around the ring. Writing the new trade overwrites the one that just left the window.

The attention code reads keys and values through a list of pages, and a flat cache is a list with one page. That is what lets the page pool store the same ring in small pieces without changing a single output bit (see `page-pool`).

Memory per instrument at fp32: 2 layers x (keys + values) x 128 slots x 32 values x 4 bytes = 65,536 bytes (64 KiB), confirmed by `cache.bytes()` and a test. This is the number the next cache phases try to shrink.

## Threading model

Not applicable yet. A cache is touched by one thread; sharding instruments across threads comes in Phase 8.

## How it is tested (oracle, differential checks, mutation checks)

Differential test against full recompute: for eight model shapes (windows 5, 8, 10, 12, 20, 128, 129, 1 to 3 layers) a stream of 700 trades is fed one at a time, and every output must equal, bit for bit, the output of `forward_all` run over the whole history so far. 700 trades wrap the ring several times. The real trained model on 40 test-day chunks of 256 trades passes the same check, and the cached output also matches PyTorch within 9.5e-7.

Other tests: the cache memory is exactly the arithmetic above; 500 steps make zero heap allocations (the test program counts every `operator new`); five instruments fed in a random interleaving give the same bits as five fed separately; `reset` starts a clean history; refused steps do not advance or change the cache.

Mutation check: 18 deliberate bugs in the ring-buffer indexing, slot writes, layer offsets, sizes and checks; all 18 are caught. Also clean under AddressSanitizer, UndefinedBehaviorSanitizer and Clang 18.

## Expected result and what would count as a surprise

Expected: identical output and a large speedup, since the work per trade drops from 128 trades to 1. A surprise would be any bit difference (a ring-buffer bug) or a speedup far below 100x (attention over 128 cached keys still costs something).

## Measured result

One pinned core, Ryzen 5 5600H under WSL2, window full, closed loop, clock overhead subtracted. Three runs; each row below pairs numbers from the same run.

| per trade | p50 | p99 | p99.9 |
|---|---|---|---|
| cached step | 2.9 to 3.0 us | 3.6 to 5.4 us | 9.4 to 27 us |
| recompute the last 128 trades, no cache | 135 to 138 us | 185 to 286 us | 281 to 750 us |

The cached step is about 45 times faster at the median (2.9 to 3.0 us against 135 to 138 us). The speedup is below 128x as predicted, because attention still reads all 128 cached keys and the matrix work per trade is not zero. These timings were taken in a different session from the earlier no-cache run (which gave 160 us), so compare only within a run.

Output is identical to full recompute over the whole history, bit for bit. One consequence worth knowing: a server without a cache that recomputes only the last 128 trades does NOT give the same answer as the trained model, because the second layer's view of the oldest trades in that window is missing their own history. On 40 real chunks, the difference between that truncated recompute and the cached stream is on average 0.0086 and at most 0.138 in standardised output units. The cache is therefore not just faster; it is the version that matches how the model was trained.
