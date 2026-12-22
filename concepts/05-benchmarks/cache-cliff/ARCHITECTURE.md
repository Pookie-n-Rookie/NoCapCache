# Cache-cliff benchmark

## In plain words

Every instrument keeps its own notes (its cache). One instrument's notes fit in the processor's fastest memory, so a step is quick. With hundreds or thousands of instruments the notes no longer fit, and each step has to fetch them from slower memory. This benchmark measures how much slower, for every cache method, so the savings from int8, a smaller window and paging can be read off one chart.

Connects to: Compares every cache method from the earlier phases.

Status: done. Code: `bench/cliff_bench.cpp`, `include/nc/access.hpp` (10 tests), `bench/plot_cliff.py`. Raw numbers: `cliff_results.csv`. Chart: `cliff.png`.

## Purpose

Answer: how does the time to process one trade grow with the number of instruments being served, and which cache method keeps it flat for longest? Token values are random, so this measures speed and memory only. It says nothing about prediction quality (that is Phases 1, 4 and 6). Counts above 184 are synthetic and exist for speed and memory only.

## Diagram

```mermaid
flowchart TD
  S["Pick N instruments<br/>1 to 10,000"] --> BU["Give each its own cache<br/>and fill the whole window"]
  BU --> TR["Make an access order<br/>round robin or skewed"]
  TR --> RUN["Time each step with the CPU timestamp counter<br/>on one pinned core"]
  RUN --> M["Median, 99th and 99.9th percentile<br/>per step"]
  M --> PL["Plot against N<br/>one line per cache method"]
  PL --> RD["Read where each line steps up<br/>as the notes outgrow fast memory"]
```

Two access orders. Round robin visits instrument 0, 1, 2, and so on in turn: the worst case for a processor cache, because an instrument's notes are always evicted before its next visit once N is large. Skewed draws each trade's instrument at random with weights taken from the real per-instrument trade counts on 2023-06-07, scaled to N instruments, so busy ones come up often and quiet ones rarely. It has no bursts, so it understates the real locality and is on the conservative side.

## Interfaces

`cliff_bench WEIGHTS [--events DIR DAY] [--counts 1,2,4,...] [--patterns rr,skew] [--methods all|ids] [--csv FILE] [--seed N]`. The library part (`nc/access.hpp`) has `round_robin_trace`, `weighted_trace`, `scaled_weights`, `zipf_weights` and a small deterministic random generator. `python bench/plot_cliff.py cliff.csv cliff.png` draws the chart.

The eight methods:

| Method | Bytes per instrument |
|---|---|
| fp32 | 65,536 |
| int8 per head | 24,576 |
| int8 per trade | 18,432 |
| paged fp32, 16 slots per page | 65,536 |
| paged int8 per head, 16 slots per page | 24,576 |
| budget 64, fp32 | 32,768 |
| budget 64, int8 per head | 12,288 |
| budget 32, int8 per trade | 4,608 |

## Data layout and memory

Flat methods allocate one cache per instrument. Paged methods take every page from one pool allocated up front, sized to hold every instrument's full window. Before timing, every instrument's window is filled, then 10% of the trace (at most 20,000 steps) is run as warm-up. The timed part is 50 x N steps, clamped to between 200,000 and 500,000. Each step is timed with the timestamp counter and the clock's own measured overhead is subtracted.

## Threading model

One thread, pinned to core 2. Nothing else was running during the sweep (checked before it started). Multi-core behaviour is Phase 8.

## How it is tested (oracle, differential checks, mutation checks)

`access.hpp` has 10 test cases: traces have the right length and range; round robin cycles in order and is exactly even; weighted draws match their weights over many samples (including negative and zero weights, which must never be drawn); scaled weights keep the shape of the real counts for any N; the same seed gives the same trace and different seeds differ. A mutation check applied 18 deliberate bugs to `access.hpp` and all 18 were caught (one more candidate was unreachable code and was removed rather than counted). The timing harness is a measurement tool and has no pass/fail test; the engine it calls is already checked bit for bit against the reference.

One bug was found in the harness itself after the run: the CSV writer did not quote method names that contain a comma, which broke parsing. The writer now quotes them, and the saved CSV was repaired by the same rule; the numbers were not touched.

## Expected result and what would count as a surprise

Expected: flat latency while all caches fit in the processor's caches, then a step up once the total passes the cache sizes, earlier for round robin than for skewed. Smaller caches should step up later. This machine is a Ryzen 5 5600H: 32 KB L1 and 512 KB L2 per core, 16 MB L3 shared, then main memory. A surprise would be a method that gets slower when it is smaller.

## Measured result

Ryzen 5 5600H, WSL2, one run per cell, p50 / p99 in microseconds per trade. Raw cells, including p99.9, mean and steps per second, are in `cliff_results.csv`. Chart:

![Latency against number of instruments](cliff.png)

**Round robin** (median / 99th percentile, microseconds per trade)

| method | bytes each | 1 | 64 | 184 | 1,000 | 5,000 | 10,000 |
|---|---|---|---|---|---|---|---|
| fp32 | 65,536 | 3.3 / 7.8 | 3.8 / 42.8 | 11.7 / 85.0 | 13.5 / 104.9 | 11.4 / 88.1 | 11.9 / 82.7 |
| int8 per head | 24,576 | 3.5 / 5.9 | 3.7 / 7.8 | 4.0 / 13.3 | 5.0 / 12.6 | 5.2 / 12.3 | 5.1 / 12.0 |
| int8 per trade | 18,432 | 3.5 / 4.4 | 3.5 / 7.7 | 3.5 / 9.5 | 4.9 / 13.9 | 4.8 / 10.1 | 4.8 / 10.8 |
| paged fp32 (16/page) | 65,536 | 3.3 / 5.5 | 3.5 / 5.3 | 4.0 / 12.9 | 7.7 / 17.7 | 7.8 / 20.1 | 7.8 / 19.3 |
| paged int8 head (16/page) | 24,576 | 3.6 / 3.8 | 3.7 / 6.6 | 3.7 / 8.1 | 5.4 / 14.3 | 5.9 / 11.6 | 5.9 / 13.9 |
| budget 64, fp32 | 32,768 | 2.2 / 2.9 | 2.3 / 3.9 | 2.3 / 5.0 | 4.8 / 16.2 | 5.0 / 12.9 | 5.0 / 12.6 |
| budget 64, int8 head | 12,288 | 2.5 / 3.5 | 2.5 / 4.5 | 2.5 / 4.2 | 2.9 / 8.5 | 3.5 / 9.3 | 3.6 / 8.1 |
| budget 32, int8 trade | 4,608 | 2.0 / 3.0 | 1.9 / 2.8 | 1.9 / 2.9 | 1.9 / 2.5 | 2.3 / 5.3 | 2.3 / 4.3 |

**Skewed** (median / 99th percentile, microseconds per trade)

| method | bytes each | 1 | 64 | 184 | 1,000 | 5,000 | 10,000 |
|---|---|---|---|---|---|---|---|
| fp32 | 65,536 | 3.2 / 5.1 | 3.4 / 6.8 | 3.5 / 10.2 | 5.1 / 14.3 | 8.1 / 16.8 | 8.5 / 18.2 |
| int8 per head | 24,576 | 3.5 / 5.1 | 3.5 / 5.3 | 3.5 / 6.1 | 3.6 / 8.3 | 4.9 / 10.3 | 5.2 / 11.9 |
| int8 per trade | 18,432 | 3.4 / 3.6 | 3.5 / 6.4 | 3.5 / 5.9 | 3.6 / 7.5 | 4.5 / 8.7 | 4.8 / 9.4 |
| paged fp32 (16/page) | 65,536 | 3.2 / 5.1 | 3.4 / 6.1 | 3.6 / 9.7 | 4.8 / 16.6 | 7.6 / 20.0 | 7.9 / 23.2 |
| paged int8 head (16/page) | 24,576 | 3.6 / 5.6 | 3.7 / 6.7 | 3.7 / 8.7 | 3.9 / 13.1 | 5.9 / 12.8 | 6.3 / 13.7 |
| budget 64, fp32 | 32,768 | 2.2 / 3.5 | 2.3 / 4.3 | 2.3 / 4.9 | 2.5 / 8.5 | 4.8 / 10.7 | 5.2 / 11.7 |
| budget 64, int8 head | 12,288 | 2.5 / 2.8 | 2.5 / 3.6 | 2.5 / 3.7 | 2.6 / 5.1 | 3.1 / 7.7 | 3.5 / 8.5 |
| budget 32, int8 trade | 4,608 | 2.0 / 2.2 | 2.0 / 2.7 | 2.0 / 2.4 | 2.0 / 3.6 | 2.3 / 6.0 | 2.6 / 6.2 |


What the numbers say:
- Alone, one instrument costs 3.3 탎 with the full fp32 cache, 3.5 탎 int8, 2.2 탎 with a 64-trade budget and 2.0 탎 with a 32-trade int8 per-trade cache. Compute is about a third less with half the window (2.2 탎) and about 40% less with a quarter of it in int8 (2.0 탎). Memory is a separate gain: the 32-trade int8 cache is 14 times smaller than fp32.
- Round robin shows the cliff for plain fp32: median 3.8 탎 at 64 instruments (4 MiB), 13.2 탎 at 128 (8 MiB) and about 11 to 14 탎 beyond; the 99th percentile rises from 43 to 108 탎. That is about 3.5 times slower, and it starts well before the 16 MB L3 is full (assumption: part of L3 is taken by other data and by how the L3 holds evicted lines; not tested).
- The int8 and budget methods have no such cliff under round robin. At 184 instruments (the real number) int8 per head is 4.0 탎, int8 per trade 3.5 탎 and the 32-trade cache 1.9 탎, against 11.7 탎 for fp32. At 10,000 instruments, fp32 is 11.9 탎 and the others are between 2.3 and 7.8 탎.
- Skewed access is gentler: fp32 stays under 3.7 탎 until 512 instruments (32 MiB), then rises to 7.4 탎 at 2,000 and 8.5 탎 at 10,000 (625 MiB). int8 per head holds 3.6 탎 up to 1,000 instruments and reaches 5.2 탎 at 10,000. The 32-trade int8 cache stays about 2.0 to 2.3 탎 up to 5,000 instruments, 2.6 at 10,000, with a 99th percentile of 6.2 탎.
- The tails move more than the medians. For fp32 at 10,000 instruments the 99th percentile is 18 탎 skewed and 83 탎 round robin, against medians of 8.5 and 11.9 탎. A latency budget set from the median would be wrong here.
- Paging itself is free to cheap while all pages are warm (3.5 vs 3.8 탎 at 64 instruments under round robin) and, in this run, paged fp32 beat flat fp32 under round robin at large N (7.8 vs 11.9 탎 at 10,000). Both caches hold the same bytes and run the same arithmetic, so this is a memory-layout effect. A likely cause is that the flat caches are separate 64 KiB blocks whose power-of-two spacing makes them compete for the same cache sets, while the pool packs pages differently. I did not test this explanation; it needs a run with the flat caches placed at an unaligned stride.
- Smaller never lost: no method was slower than a larger one with the same format at any N, within the noise below.

Noise and limits:
- Each cell is one run. Two isolated spikes are visible and not repeated at the next point: fp32 at 8 instruments under round robin (5.2 탎 against 3.5 to 3.7 around it) and int8 per head at 128 (8.3 탎, with 4.0 at 184 and 3.6 at 256). I treat them as interference from the machine (a laptop, under WSL2), and draw no conclusion from them. The fp32 jump at 128 is different: it does not come back down.
- One processor, one core, laptop power settings, no repeats; absolute numbers will differ elsewhere. The shape (a step up once the total outgrows the fast caches, and later steps up for smaller caches) is the result.
- The access orders are two extremes, not a replay of real traffic. Random token values: speed only.
