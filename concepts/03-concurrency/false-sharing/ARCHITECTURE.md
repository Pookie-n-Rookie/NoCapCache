# False sharing

## In plain words

Processors move memory in 64-byte chunks called cache lines. If two cores each work on their own number but the two numbers sit on the same line, the line has to be passed back and forth between the cores, and both slow down even though nothing is logically shared. This is measured with and without the fix (padding each number onto its own line).

Connects to: The queue layouts (spsc-queue) and the per-worker statistics (sharding-pinning) are padded for this reason.

Status: done. Code: `bench/fs_bench.cpp`. Raw numbers: `fs_results.csv`.

## Purpose

Show that false sharing is real on this machine and how big it is, so the padding in the rest of the project is justified by a measurement, not by habit.

## Diagram

```mermaid
flowchart TB
  subgraph BAD["Before: two counters on the same 64-byte cache line"]
    L1["Cache line: counter A + counter B"]
    C1["Core 1 updates A"] --> L1
    C2["Core 2 updates B"] --> L1
    L1 --> SL["The line bounces between cores,<br/>both slow down"]
  end
  subgraph GOOD["After: padding puts each counter on its own line"]
    LA["Cache line: counter A"]
    LB["Cache line: counter B"]
    D1["Core 1 updates A"] --> LA
    D2["Core 2 updates B"] --> LB
    LA --> FA["No fighting"]
    LB --> FA
  end
```

## Interfaces

`fs_bench [--cpus 2,4,6,8,10] [--reps 7] [--counter-ops N] [--queue-items N] [--csv FILE]`.

Experiment A: T threads (1 to 5), each pinned to its own physical core, each doing 100 million increments of its own counter. Packed: the counters are neighbours in one array. Padded: each counter is aligned to 64 bytes. The result is wall time per increment of one thread. Experiment B: one producer and one consumer through the SPSC queue, packed against padded layout (see the spsc-queue document).

## Data layout and memory

Packed counters: 8 bytes each, 8 per cache line. Padded counters: 64 bytes each. The cost of padding is that memory (56 bytes per counter), irrelevant for a handful of counters.

## Threading model

Threads are pinned to cpus 2, 4, 6, 8 and 10, which are five different physical cores (the cpu numbers come in sibling pairs: 0 and 1 are one core, 2 and 3 the next, and so on). Threads wait on a start flag so they begin together. Each case runs 7 times.

## How it is tested (oracle, differential checks, mutation checks)

The benchmark checks its own work: every counter must end at exactly the number of increments and the queue sum must match, otherwise it prints a warning. There is no pass or fail test, because a timing measurement has no exact expected value. The queue it uses is tested in the spsc-queue document.

## Expected result and what would count as a surprise

Expected: with one thread there is nothing to share, so no difference; with more threads, packed gets steadily worse as more cores fight over the one line. A surprise would be no difference (for example if the compiler kept the counters in registers).

## Measured result

Wall time per increment in nanoseconds (median of 7, in brackets the min to max):

| Threads | Packed | Padded | Packed is slower by |
|---|---|---|---|
| 1 | 1.10 (1.10 to 1.12) | 1.24 (1.22 to 1.28) | no sharing with one thread (padded looked 12% slower, unexplained) |
| 2 | 6.93 (5.93 to 14.2) | 1.58 (1.55 to 1.96) | 4.4 times |
| 3 | 15.8 (14.4 to 18.0) | 1.25 (1.24 to 1.39) | 12.6 times |
| 4 | 32.3 (9.3 to 35.5) | 1.54 (1.38 to 1.80) | 21 times |
| 5 | 45.1 (16.8 to 47.5) | 1.91 (1.69 to 4.12) | 24 times |

The padded counters stay at 1.2 to 1.9 ns however many threads run, which is what independent work should do. The packed ones get 40 times slower from one thread to five. The queue layout matters far less (15% in the median, ranges overlapping), because its two indices are only touched once per item and the cached copies avoid most of the traffic.

Limits: one laptop processor; the single-thread difference (padded 12% slower) is small and I did not investigate it; the packed 4-thread range is wide (9 to 35 ns), so treat the exact multipliers as rough and the order of magnitude as the result.
