# Page pool

## In plain words

Instead of giving every instrument one big block of memory for its notes, the notes are kept in small fixed-size pages taken from one shared pool, and each instrument takes a page only when it needs one. A new instrument with 20 trades of history holds 2 or 3 small pages, not a whole window. When an instrument is dropped, its pages go straight back for someone else. Nothing is allocated while trades are flowing. When memory runs short, an instrument is either admitted whole or not at all, or it starts over cleanly; it never answers from a history with a hole in it.

Connects to: Holds the kv cache memory (fp32 or int8). The eviction phase will use it to free pages from instruments that matter less.

Status: done. Code: `concepts/02-cache-methods/page-pool` (the pool itself) and `PagedCache` in `concepts/01-model/transformer` (`engine.hpp`, `engine_avx2.cpp`).

## Purpose

Answer one question with numbers: what does paging memory in fixed pages buy over one fixed block per instrument, and what does it cost? The mechanism has to be exact (output bit for bit the same as the flat cache), cheap (no allocation, no slowdown that shows), and honest about the case where the pool runs out.

## Diagram

```mermaid
flowchart LR
  subgraph INST["Instruments owned by one worker"]
    A["Instrument A<br/>busy, full window"] --> PA["Pages: 1 2 3 4 5 6 7 8"]
    B["Instrument B<br/>just started"] --> PB["Pages: 9"]
  end
  PA --> POOL
  PB --> POOL
  subgraph POOL["Page pool, allocated once at startup"]
    USED["Pages in use"]
    FREE["Free list<br/>pages ready to reuse"]
  end
  FREE -->|"instrument needs a page<br/>(page comes back zeroed)"| USED
  USED -->|"cache released<br/>or destroyed"| FREE
```

Pages are never allocated or freed during processing. If the free list is empty, the step is refused and counted; it never crashes and never allocates. Three policies decide what a refused instrument does (below). Which instrument should get the memory is the next phase.

How one instrument finds its notes. Trade number `p` goes in slot `p % 128` of a ring. A page holds `P` slots (a multiple of 8, so a chunk of 8 never crosses a page). The instrument's small page table says which pool page holds each run of `P` slots.

```mermaid
flowchart LR
  T["Trade number p"] --> S["slot = p mod 128"]
  S --> PG["page index = slot / P<br/>offset = slot mod P"]
  PG --> TAB["Page table of this instrument<br/>(one number per page)"]
  TAB --> PAGE["Pool page<br/>keys and values of P trades,<br/>for both layers"]
  PAGE --> ATT["Attention reads 8 trades at a time<br/>from the page, then moves to the next"]
```

## Interfaces

`PagePool` (`include/nc/page_pool.hpp`), a plain fixed set of equal pages:
- `init(page_bytes, n_pages)` allocates and zeroes everything once, 64-byte aligned. Refuses a size that is not a multiple of 64, a zero count, or a size that overflows.
- `acquire()` takes a page off the free list (O(1)) and zeroes it; returns `kNone` and counts a failure if none are free. `release(id)` puts it back; a bad id or a page that is already free is refused and changes nothing.
- `reserve(n)` promises n pages to one caller, all or nothing; promised pages stay on the free list but `acquire()` will not give them to anyone else. `acquire_reserved()` takes one of the promised pages, `unreserve(n)` gives back an unused promise.
- Counters: `in_use`, `free_pages`, `reserved`, `available`, `high_water`, `failed_acquires`.

`PagedCache` and the engine (`include/nc/engine.hpp`):
- `Engine::page_bytes(format, page_slots, &bytes)` gives the page size this model needs; the pool must be made with exactly that.
- `Engine::make_paged_cache(cache, pool, format, page_slots, policy)` makes an empty cache; `pool` is a `std::shared_ptr<PagePool>`, which the cache keeps alive, so a pool can never be freed under it. It takes no page until its first trade.
- `MemoryPolicy`: `Greedy` refuses the trade and keeps what it has (the trade is missing from its history afterwards, so this exists only as a baseline); `ResetOnRefusal` (the default) refuses the trade, gives every page back and starts a clean history on the next trade; `ReserveWindow` promises itself a full window of pages on its first trade or is refused outright and holds nothing, and once admitted can never be refused for memory.
- `Engine::step(paged_cache, token, out)` is the same call as for the flat cache. It also returns false when the next trade needs a page the pool cannot give; what happens to the cache then depends on its policy.
- `cache.pages_held()`, `bytes_held()`, `refused_for_memory()`, `memory_resets()`, and `cache.release()` (give every page back, return any unused promise, and forget the history). Destroying or move-assigning a cache does the same.

## Data layout and memory

A page holds `P` trades for every layer. Inside one layer's block: fp32 = keys `[32][P]` then values `[P][32]`; int8 adds the key scales `[groups][P]` and value scales `[P][groups]`. The attention code is the same code as before; a flat cache is simply a list with one page.

| format | bytes per page, 8 trades | bytes per page, 16 trades | one full window of 128 |
|---|---|---|---|
| fp32 | 4,096 | 8,192 | 65,536 |
| int8, scale per head | 1,536 | 3,072 | 24,576 |
| int8, scale per trade | 1,152 | 2,304 | 18,432 |

(Computed from the formula and checked by tests; the full-window column equals the flat cache's `bytes()` exactly, so paging costs no memory when the page size divides the window.)

Bookkeeping per instrument: a 112-byte struct plus 4 bytes per page (32 bytes at 16 trades per page), against 184 bytes for the flat cache's struct. Under 0.3% of a 64 KiB cache either way.

What paging saves is the history that has not arrived yet. An instrument with 20 trades of history holds, at fp32: 12,288 bytes with 8-trade pages (3 pages, 81% less than the flat 65,536), 16,384 with 16-trade pages (2 pages, 75% less) or 32-trade pages (1 page, 75% less), 32,768 with 64-trade pages (50% less), and the full 65,536 with 128-trade pages (the same as flat). Smaller pages waste less on a young instrument; the cost is a longer page table to walk (measured below).

At full windows, memory per instrument is the same as the flat cache, so instruments per GiB are too: 16,384 at fp32, 43,690 with int8 per head, 58,254 with int8 per trade.

## Threading model

One pool belongs to one worker thread and is not locked. That fits Phase 8: each worker owns its instruments and its own pool, so pages never cross threads. Using one pool from two threads is not supported.

## How it is tested (oracle, differential checks, mutation checks)

Pool (`tests/pagepool_tests.cpp`, 14 cases): argument validation including size overflow; a failed re-init leaves a working pool alone; pages are 64-byte aligned, distinct, and do not overlap (each is filled with its own marker and read back); pages come back zeroed; exhaustion is counted and does not disturb state; bad ids and double release are refused; high-water mark; counters reset on re-init; 20,000 random acquire/release operations checked against a simple model (no page ever handed out twice, counts always agree); reservations are all or nothing, keep pages from other users, can be partly given back, and agree with a simple model over 20,000 random operations; no heap allocation in acquire, release or reserve.

Paged cache (16 cases at the end of `concepts/01-model/transformer/tests/engine_tests.cpp`; the engine file has 38 in all):
- Output equals the flat cache bit for bit for all three formats, five model shapes, page sizes 8, 16, 32, 64 and 128, 500 trades each (several ring wraps). The fp32 paged cache also equals a full recompute over the whole history.
- Page sizes match the arithmetic above; a full window of pages equals the flat cache's size.
- Pages held after every one of 400 trades equal `ceil(min(n, window) / P)`, and the pool's count agrees.
- 24 instruments in one pool, random interleaving, all formats: every instrument matches its own flat twin bit for bit, and every page is held by exactly one instrument (pool count equals the sum over instruments).
- Running out: a refused step leaves the cache, the output buffer and the history unchanged, is counted, and the same trade goes through once memory is freed.
- Pages given back with old data in them and reused carry nothing over; a released cache starts a fresh history and takes pages from the pool again.
- Mismatched pools, page sizes, windows needing more than 64 pages, a cache from another engine, unknown tokens and null outputs are refused without taking a page.
- Move, move-assign and destroy return exactly the right pages.
- All three policies equal the flat cache when memory is plentiful.
- Reset on refusal: the refused trade writes nothing, the cache gives its pages back and counts a reset (a cache holding nothing counts none), and after the reset it equals a brand new cache fed from the next trade, so there is no hole.
- Reserve window: with room for two instruments, the first two are admitted (the pool shows 8 promised, 1 taken), the third is refused holding nothing, the two admitted ones run 400 trades each without ever being refused and stay bit-exact, and when one is released the waiting one is admitted and an unused promise returns to the pool. A bad token or a pool smaller than one window reserves nothing.
- A cache keeps its pool alive: the owner lets go first and the cache still steps and releases (this is also a use-after-free check under AddressSanitizer); the pool is freed only after the last cache.
- 400 steps, including every step that takes a page, make zero heap allocations.

Mutation check: 65 deliberate bugs across the pool, the page arithmetic, the page-table walk, the layouts, the bookkeeping, the reservation and the policies. 63 are caught. Two were judged equivalent and removed: skipping the zero-fill at `init` (every page is zeroed again when handed out, so it only changes when memory is first touched), and not pointing unheld pages at null (they are never read). Two checks were found redundant by this process and deleted from the code: an empty pool is already refused because its page size (0) never matches, and the admission test only needs `n == 0` because an empty history holds nothing and has promised nothing.

Also clean under AddressSanitizer, UndefinedBehaviorSanitizer and Clang 18, and the 22 earlier engine tests, which include int8 and bit-identity checks, still pass unchanged after the attention code was changed to walk a list of pages.

## Expected result and what would count as a surprise

Expected: identical output, a step that costs about the same as before (one extra pointer load per 8 trades), a few tens of nanoseconds to take a page, and large savings only while instruments are young. Surprises would be any slowdown above a few percent, or paging helping at steady state (it cannot: a full window needs the same bytes either way).

## Measured result

One pinned core, Ryzen 5 5600H under WSL2, trained model, full window, closed loop, 200,000 steps per row, clock overhead subtracted. Two runs; the second is in brackets. Compare only within a run: this session's flat step (p50 3.3 to 3.4 us) is slower than the 2.9 to 3.0 us measured in the cache phase, which is machine noise between sessions.

| fp32, one instrument | p50 | p99 | p99.9 |
|---|---|---|---|
| flat cache | 3,417 ns [3,333] | 5,791 [5,887] | 15,583 [16,151] |
| paged, 8 trades per page | 3,557 [3,441] | 5,139 [5,251] | 11,423 [11,399] |
| paged, 16 | 3,467 [3,351] | 7,243 [4,403] | 35,583 [12,319] |
| paged, 32 | 3,397 [3,323] | 5,411 [6,139] | 11,703 [16,511] |
| paged, 64 | 3,367 [3,293] | 5,019 [3,771] | 10,751 [10,399] |
| paged, 128 | 3,367 [3,293] | 5,663 [6,079] | 11,903 [18,799] |

At the median, paging costs between nothing and about 140 ns (4%, with the smallest pages); the tails jump around between runs by more than the differences between rows, so no tail difference is claimed. For int8 (first run, p50), per head flat is 3,647 ns and paged is 3,677 to 3,817; per trade, 3,627 flat and 3,647 to 3,787 paged: also within about 5%.

Taking a page is cheap: `acquire` (including zeroing a 4 KiB page) is about 54 ns at p50 (p99 78 ns). In a cold instrument, a step that takes a page is about 70 ns slower at the median than one that does not (2,415 ns against 2,345 with 8-trade pages), which is the same cost. Steps on a cold instrument are faster than on a full one (about 2.3 us against 3.4 us) simply because there is less history to attend over.

Real-data replay. One day of real trades, 2023-06-07, all 184 instruments, 21,468,514 trades in global time order, fp32, 16 trades per page, starting cold at 00:00 UTC (as after a restart). Arrival times and instruments are real; token values are a stand-in because the pool does not look at them. A fixed block per instrument would take 11.50 MiB from the first moment.

| event time | instruments with trades | with a full window | pool in use |
|---|---|---|---|
| 1 s | 74 | 0 | 0.59 MiB |
| 10 s | 183 | 4 | 2.55 MiB |
| 60 s | 184 | 36 | 7.05 MiB |
| 5 min | 184 | 172 | 11.36 MiB |
| 30 min and after | 184 | 184 | 11.50 MiB |

So paging saves memory only in the first minutes. Every instrument on the test day had at least 10,647 trades, and even the quietest filled its window within 30 minutes; from then on the pool holds exactly what fixed blocks would: 11.50 MiB at fp32, and 4.31 MiB with int8 per head (same replay). Paging alone does not shrink a steady state. What it does is make memory something that can be handed back and forth, which is what the eviction phase needs.

Filling a pool for real (`pagepool_bench fill`). A 64 MiB pool, each instrument admitted with a full window of real steps until the pool refuses, counted rather than calculated. The flat cache is 65,536 bytes per instrument, so 1,024 fit.

| trades per page | window 128: bytes per instrument | wasted | fit in 64 MiB | window 100: bytes per instrument | wasted | fit in 64 MiB |
|---|---|---|---|---|---|---|
| flat cache | 65,536 | 0% | 1,024 | 53,248 | 3.8% | 1,260 |
| 8 | 65,536 | 0% | 1,024 | 53,248 | 3.8% | 1,260 |
| 16 | 65,536 | 0% | 1,024 | 57,344 | 10.7% | 1,170 |
| 32 | 65,536 | 0% | 1,024 | 65,536 | 21.9% | 1,024 |
| 48 | 73,728 | 11.1% | 910 | 73,728 | 30.6% | 910 |
| 64 | 65,536 | 0% | 1,024 | 65,536 | 21.9% | 1,024 |
| 128 | 65,536 | 0% | 1,024 | 65,536 | 21.9% | 1,024 |

(Waste is measured against exactly one slot of memory per trade of window; the flat cache itself rounds a window of 100 up to 104.) So a page size that divides the window costs nothing, one that does not wastes up to the unused tail of the last page: 11% at 48 trades per page with a window of 128, up to 31% with a window of 100. Eight trades per page is never worse than the flat cache. With int8 per head at window 128 the same pattern holds: 24,576 bytes per instrument, 2,730 fit in 64 MiB (the arithmetic says 2,730.7), 48 trades per page again 11% worse. Instruments per GiB: 16,384 (fp32), 43,680 measured (int8 per head).

Running out of memory. The same one-day replay (184 instruments, 21,468,514 trades, fp32, 16 trades per page) into pools smaller than full demand, for each policy. "Full-window answers" is the share of all trades that were answered from a complete 128-trade history; a trade answered from a short or fresh history, or refused, does not count.

| pool | policy | trades refused | full-window answers | instruments with a full window at the end | resets |
|---|---|---|---|---|---|
| 50% | greedy (old behaviour) | 44.4% | 55.6% | 27 | 0 |
| 50% | reset on refusal | 3.7% | 79.6% | 79 | 173,921 |
| 50% | reserve a full window | 27.1% | 72.9% | 92 | 0 |
| 25% | greedy | 66.2% | 33.8% | 7 | 0 |
| 25% | reset on refusal | 8.1% | 55.4% | 28 | 380,067 |
| 25% | reserve a full window | 50.2% | 49.8% | 46 | 0 |

Reading it. Greedy is the worst on every column: most of the pool ends up locked inside half-filled instruments, 157 instruments stop getting answers, and later trades come from histories with holes. Reset on refusal wins on the share of trades answered well, but it is churn: the pool keeps filling and being thrown away (174k resets at 50%), so each instrument spends much of its time re-warming and only 79 of 184 end with a full window. Reserving a full window is the clean policy: 92 instruments (exactly half, as the pool allows) are served perfectly and never refused, the other 92 get nothing and know it, and nothing is ever answered from a broken history. Which is better depends on whether serving every instrument sometimes or some instruments always is what you want; choosing who gets memory is the next phase.

Is the 184-instrument day stale? How long do 128 trades span? Over every trade of the day, the last 128 trades of an instrument cover a median of 25.7 s, but a long tail: p99 920 s (15 minutes), p99.9 1,586 s, and the single worst case 3,846 s (about 64 minutes). An instrument's worst window, median over instruments, is 1,117 s. So for the quiet instruments a "full window" is often a window of old history.

Idle release. Give an instrument's pages back after it has had no trade for T seconds (full-demand pool, reset policy):

| idle time T | idle releases | average memory in use | full-window answers | instruments with a full window at the end |
|---|---|---|---|---|
| off | 0 | 11.49 MiB | 99.89% | 184 |
| 300 s | 2 | 11.49 MiB | 99.89% | 184 |
| 60 s | 4,263 | 10.63 MiB (-7.5%) | 98.58% | 150 |
| 10 s | 262,452 | 5.00 MiB (-56%) | 83.11% | 24 |

This is the real trade-off between memory and quality, and it is steep. The 184 instruments are so busy that a long idle time never triggers: at 300 s almost nothing is released. At 60 s memory drops 7.5% and 1.3 points of answers are lost. At 10 s memory more than halves but one trade in six is answered from a short, freshly restarted history. Idle release helps most when it is combined with a small pool: a 50% pool with the reserve policy and a 60 s idle release answers 87.5% of trades from a full window (against 72.9% without the release), refuses 12.4% (against 27.1%), and 89 instruments end with a full window; 11 instruments are never served at all. It buys real extra capacity because the instruments it frees are exactly the quiet ones, and a quiet instrument's old window is least useful.

What this changes about the conclusion. Paging by itself still saves nothing at steady state with busy instruments: 11.50 MiB either way. The saving comes from what paging makes possible: handing pages back from idle instruments (up to a 56% lower average footprint, at a quality cost), admitting instruments whole under a hard memory limit, and never serving a broken history. How much to give up for how much memory is a policy question, and Phase 6 takes it up with a proper measure of which old trades and which instruments deserve the memory.

Replay speed (a side number, not a benchmark): about 96 s for the day at full demand including reading and merging 184 files, 0.22 million trades per second.
