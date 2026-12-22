# Core scaling

## In plain words

How much faster the engine gets when it is given more cores, from 1 to 5 workers, on the real mix of instruments (a few very busy, many quiet).

Connects to: Measures sharding-pinning (and through it the queue and the engine).

Status: done. Code: `bench/scale_bench.cpp`. Raw numbers: `scale_fp32.csv`, `scale_int8_balanced.csv`, `scale_repeats_balanced.csv`.

## Purpose

Answer: how many trades per second can the whole system process with 1 to 5 workers, how close is that to a perfect straight line, and what latency does a trade see when the system is busy but not overloaded?

## Diagram

```mermaid
flowchart LR
  A["Workers = 1 to 5<br/>assignment hash, round robin or balanced"] --> R["Pin router and workers,<br/>build 184 instruments,<br/>draw 1.5 million trades with real trade-count weights"]
  R --> SAT["Saturated run:<br/>router pushes as fast as the queues accept"]
  SAT --> RATE["Maximum trades per second"]
  RATE --> PACE["Paced run at 70% of that rate:<br/>trades arrive on a schedule"]
  PACE --> LAT["Latency from each trade's scheduled time<br/>to its answer"]
  RATE --> PL["Compare with the ideal straight line"]
  PL --> EX["Explain the gap:<br/>uneven load, per-step slowdown"]
```

A plateau is a legitimate result and gets explained, not hidden.

## Interfaces

`scale_bench WEIGHTS [--events DIR DAY] [--workers 1,2,3,4,5] [--assign hash|rr|balanced|all] [--format fp32|int8head|int8token] [--budget K] [--load 0.7] [--instruments 184] [--events-count N] [--cpus ...] [--producer-cpu N] [--csv FILE]`. The router runs on cpu 0 and the workers on cpus 2, 4, 6, 8, 10. Which instrument each trade belongs to is drawn with its real trade count on 2023-06-07 as the weight (busiest instrument 15.9% of trades). Token values are random, so this measures speed only.

## Data layout and memory

184 instruments, one flat cache each (fp32 64 KiB, or int8 per head 24 KiB), 11.5 MiB (fp32) or 4.3 MiB (int8) in total, split among the workers by the assignment.

## Threading model

The saturated run measures the maximum: the router waits when a queue is full. The paced run is open loop: the router keeps to a schedule at 70% of the saturated rate, and each trade's latency starts at its scheduled time, not at the moment the router managed to enqueue it, so waiting behind a backlog counts (otherwise a stall would hide itself). Speedup is against the 1-worker run of the same session.

## How it is tested (oracle, differential checks, mutation checks)

The benchmark refuses to report a run in which the number of trades processed differs from the number sent. The system it drives is tested bit for bit against a single engine (sharding-pinning document). The access-trace generator it uses has its own 10 tests and mutation check (cache-cliff document). There is no pass or fail test on the timings.

## Expected result and what would count as a surprise

Expected: sub-linear scaling, better with balanced assignment than with a hash, a median latency of a few microseconds (the step plus a short wait), and a tail that grows as the machine gets busy. A surprise would be scaling above the straight line (possible, because each worker's data is smaller and fits better in its cache) or a flat line (a router limit).

## Measured result

Ryzen 5 5600H laptop under WSL2, 1.5 million trades per run, fp32, 5 workers at most. Saturated trades per second (and speedup) against one worker, first session:

| Workers | Hash | Round robin | Balanced |
|---|---|---|---|
| 1 | 238,760 (1.00) | 247,758 (1.00) | 234,098 (1.00) |
| 2 | 384,841 (1.61) | 401,527 (1.62) | 437,946 (1.87) |
| 3 | 484,775 (2.03) | 352,728 (1.42) | 602,265 (2.57) |
| 4 | 553,919 (2.32) | 470,894 (1.90) | 746,278 (3.19) |
| 5 | 650,497 (2.72) | 567,388 (2.29) | 814,853 (3.48) |
| Imbalance at 5 workers | 1.67 | 1.75 | 1.00 |

A second session after I made a small change to the worker loop gave, at 5 workers: hash 2.92 times, round robin 2.51, balanced 3.46. Eight more balanced runs of 1 and 5 workers across the two sessions gave 5-worker speedups of 3.83 to 4.53 times (efficiency 77% to 91%) and 5-worker rates of 812,000 to 1,038,000 trades per second. So balanced assignment reached about 3.5 to 4.5 times one worker on 5 workers, and the hash only about 2.7 to 2.9 times. The load imbalance explains the hash result: the hash gives the busiest worker 1.67 times its fair share, and a system is only as fast as its busiest worker. Balanced assignment makes every worker's share equal (1.00).

What limits the balanced case: at 5 workers the median time inside one step rose from 3.5 to 4.6 microseconds (+30%) in the same run, which on its own explains an efficiency of about 77%. Likely causes are the shared L3 cache and memory system and the laptop lowering its clock when more cores are busy; I did not test which. The router reached about 1.0 million trades per second at most and the queue alone can do 36 million items per second, so the router is probably not the limit, but I did not test that by isolating it. Beyond 6 workers the busiest instrument alone (15.9% of the load) would cap sharding at about 6.3 times.

Latency, paced at 70% of the maximum: the median end-to-end time is 3.5 to 5.5 microseconds with one worker (step 3.4 to 4.6) and 5 to 11 microseconds with five, so queueing adds 0 to 7 microseconds in the typical case. The tail is not trustworthy: the same one-worker setup gave a 99th percentile of 0.93 ms in one run and 93 ms in another, and across all runs 99th percentiles ranged from 0.06 ms to 137 ms, with one 1.6-second stall in a single int8 run. Identical configurations differing by 100 times means the tail is dominated by the machine (a laptop running Windows with WSL2: other processes, power management) and not by the design. I will not quote a tail latency from this machine as a result.

int8 per head (balanced, one run): 3.13 times at 5 workers, no better than fp32. A smaller cache did not help scaling here, and a single run per setting does not support a stronger statement; the int8 run was also made after several heavy runs, with a warm laptop.

Limits: one machine, one core per worker with the sibling hardware thread idle, noisy; the speedups range by 25% between sessions (single-worker speed itself drifted from about 265,000 to 181,000 trades per second between sessions, so absolute numbers are not comparable across sessions); the balanced assignment knew the load in advance. The shape is what to take away: scaling is clearly sub-linear, balanced assignment matters more than any other choice, and tails need a quieter machine and repeated runs before they can be quoted.
