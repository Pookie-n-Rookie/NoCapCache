# Staleness

## In plain words

How old is the information when the answer comes out? During a rush of trades, answers that come out late describe a market that has already moved on. This document replays a real busy stretch of the test day, with and without conflation, and measures delay, drops and how many answers were already out of date.

Connects to: Reports on conflation (conflation document), runs on the sharded server (sharding-pinning).

Status: done. Code: `bench/burst_bench.cpp`. Raw numbers: `burst_results.csv`.

## Purpose

Show what bursts do to latency and staleness on a realistic arrival pattern, and what conflation changes, including its cost.

## Diagram

```mermaid
flowchart LR
  A["Trade happens<br/>exchange time (real timestamp)"] --> B["Scheduled arrival<br/>(time compressed)"]
  B --> C["Waits in the worker's queue"]
  C --> D["Worker finishes the step"]
  D --> E["Answer out"]
  A -. "latency = answer time minus scheduled arrival" .-> E
  D -. "staleness: how many NEWER trades of the same<br/>instrument had already arrived when this answer came out" .-> E
```

Latency says how long a trade waited and was processed. Staleness says whether the answer was already out of date when it appeared, which is what matters when old news is worthless.

## Interfaces

`burst_bench WEIGHTS EVENTS_DIR DAY [--seconds 600] [--max-events 1500000] [--workers 4] [--loads 0.5,0.8,1.0,1.3] [--assign hash|rr|balanced] [--format fp32|int8head|int8token] [--queue 4096] [--batch 1024] [--reps 1] [--csv FILE]`.

How a run is built: (1) the busiest 600-second stretch of 2023-06-07 by number of trades is found (it starts 35,757 s into the day) and all its trades, from 184 instruments, are taken in exchange time order: 586,530 trades; the real mean rate is 978 per second and the busiest second has 4,713 (4.8 times the mean). (2) The saturated rate of the server on those trades is measured (best of three). (3) For each load L the real timestamps are compressed in time so that the mean offered rate is L times the saturated rate; the shape of the traffic (quiet stretches, rushes, which instruments are busy when) is the real one. A load of 0.5 still contains rushes above the saturated rate. Token values are random (speed only), arrival times and instrument mix are real.

## Data layout and memory

Per run: one record per trade for due times, plus the workers' logs (16 bytes per processed trade): 586,530 trades is about 9 MB of log.

## Threading model

The router on cpu 0 follows the schedule with a busy wait (open loop: each trade's latency starts at its scheduled time, so a router that is held up by a full queue does not hide the delay) and 4 workers on cpus 2, 4, 6, 8 with balanced assignment. Staleness is computed after the run from the logs: for each answer, the trades of that instrument due before the answer's finish time are counted by binary search; those newer than the answered trade are the "not yet reflected".

## How it is tested (oracle, differential checks, mutation checks)

The benchmark checks that processed plus dropped equals the number of trades sent and stops otherwise. The machinery it relies on (the server, the logging, the conflation rule) is tested in the sharding-pinning and conflation documents. The staleness count itself has no separate test; it is straightforward but only covered by that consistency check and by the numbers being plausible (zero not-yet-reflected trades is impossible with conflation off at overload, and the table shows large values there).

## Expected result and what would count as a surprise

Expected: without conflation, delay and staleness explode as the load approaches and passes the saturated rate; with it, delay stays small and stale answers become rare, with part of the trades dropped. A surprise would be conflation not helping, or helping only at overload.

## Measured result

Median of 5 repetitions per cell (4 workers, fp32, balanced, queue of 4,096 per worker); "mean load" is the mean offered rate divided by the saturated rate of 707,213 trades per second measured in this session:

| Mean load | Conflation | Dropped | p50 | p99 (min to max of 5) | p99.9 | Answers already out of date | Newer trades not yet reflected (mean) |
|---|---|---|---|---|---|---|---|
| 0.5 | off | 0.0% | 22.1 µs | 19.3 ms (5.09 ms to 28.0 ms) | 22.0 ms | 50.9% | 37.10 |
| 0.5 | on | 33.4% | 5.9 µs | 234.5 µs (129.5 µs to 309.0 µs) | 796.7 µs | 7.3% | 0.25 |
| 0.8 | off | 0.0% | 441.6 µs | 39.9 ms (30.1 ms to 58.6 ms) | 42.8 ms | 72.0% | 154.83 |
| 0.8 | on | 37.3% | 7.0 µs | 269.8 µs (175.0 µs to 375.8 µs) | 906.2 µs | 10.0% | 0.32 |
| 1.0 | off | 0.0% | 8.35 ms | 68.1 ms (43.4 ms to 79.2 ms) | 69.5 ms | 86.8% | 406.22 |
| 1.0 | on | 39.2% | 8.1 µs | 220.7 µs (178.3 µs to 665.6 µs) | 423.7 µs | 11.6% | 0.37 |
| 1.3 | off | 0.0% | 104.2 ms | 218.2 ms (181.3 ms to 285.7 ms) | 219.5 ms | 96.9% | 2358.03 |
| 1.3 | on | 43.6% | 12.0 µs | 219.1 µs (211.3 µs to 235.9 µs) | 448.8 µs | 15.0% | 0.48 |

What the table says:
- Without conflation the delay is already large at half load: the 99th percentile is 19 ms (5 to 28 ms across repetitions), because the real traffic comes in rushes, with many trades of the same instrument at once, and the busiest instrument's worker cannot keep up with a rush even when the average is low. Half of the answers are already out of date when they appear. At full average load the median itself is 8 ms and 87% of the answers are out of date; at 1.3 times it is permanent overload (the router also cannot keep to the schedule: the runs take 1.3 to 1.4 times as long as the schedule), the median is 104 ms and 97% of the answers are stale.
- With conflation the 99th percentile is 0.2 to 0.3 ms at every load (the cell ranges are 0.13 to 0.67 ms), the median 6 to 12 µs, and 7% to 15% of the answers are out of date. The runs keep to the schedule. The price: 33% to 44% of the trades are dropped, and the answers computed from the remaining ones are less accurate (the conflation document: the cost is between nothing and 0.008 R-squared for volatility and 0.02 for the gap, since the drop rates lie between the 0% and 50% rows).
- The largest single latency with conflation was 14.7 ms (one of 5 repetitions at load 0.5), against up to 290 ms without.

An important limit on how to read these loads. To make a 600-second stretch overload a four-worker system, its 586,530 trades were replayed in about 1 to 2 seconds, so "load 0.5" means a market about 360 times busier than the real day (and "load 1.3" about 940 times). At real speed this stretch offers 978 trades per second to a system that can do 707,000, which is 0.14% load, and conflation would never trigger. The high drop rate even at load 0.5 comes from this compression: the exchange timestamps have 1 ms resolution, so trades inside one millisecond are treated as simultaneous, and compressing time turns each such millisecond into a few microseconds, shorter than one model step. So these results describe how the system behaves when the traffic is far heavier than the real day, for example a much larger universe of instruments on the same cores, or a much slower model; they are not a claim that today's traffic needs conflation.

Other limits: one stretch of one day; one run shape; the replay router is one thread; staleness counts trades, not time; a laptop with timing noise (the ranges of the repetitions are shown for the 99th percentile; they are wide without conflation and narrow with it).
