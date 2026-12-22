# Timing harness

## In plain words

A stopwatch that is accurate to a few nanoseconds, plus a way to summarise thousands of timings. It reports the slowest cases, not just the average.

Averages hide the problems that matter in trading software. A system that is fast 999 times and very slow once can still be useless. Every speed claim in this project comes from this one tool, so the numbers are comparable.

Connects to: Every benchmark and every latency chart uses it.

Status: not built.

Written before the code. Updated afterwards with measured numbers only.

## Purpose
One shared way to time things in nanoseconds and to summarise the results as distributions. Every benchmark and every latency claim in the project goes through it.

## Clock
- Preferred: the CPU cycle counter (rdtsc), converted to nanoseconds with a calibration against the OS clock at startup.
- Fallback: the OS monotonic clock, used when the cycle counter is not stable (this can happen under WSL2, to check).
- The harness measures its own overhead (back-to-back clock reads) and reports it, so readers know the floor.

## Histogram
- Fixed memory, allocated once. Recording a value never allocates and never takes a lock.
- Bucket layout: exact for small values, then logarithmic with a fixed relative error, in the style of HDR histograms.
- One histogram per thread, merged at the end, so threads never share a counter.
- Reports: count, min, median, p99, p99.9, max, and the relative error of the buckets.

## Coordinated omission
If a test waits for a slow response before sending the next request, slow moments are under-counted. The harness supports timing from the intended send time, not the actual one, so stalls show up in the results. This is a known measurement trap and the main reason for a custom harness.

## Interface sketch
- `Clock`: now() in ns, overhead(), calibration info
- `Histogram`: record(ns), merge(other), percentile(p), summary()
- `ScopedTimer` and a manual start/stop pair for hot code
- A runner that does warm-up, repeats, pins the thread, and prints a stable report format

## Diagrams

How one measurement is taken:

```mermaid
flowchart LR
  A["Warm-up runs<br/>discarded"] --> B["Pinned timed loop"]
  B --> C["Read clock: start"]
  C --> D["Code under test"]
  D --> E["Read clock: end"]
  E --> F["Subtract the measured<br/>clock overhead"]
  F --> G["Record in this thread's<br/>histogram"]
  G --> B
  G --> H["At the end: merge all<br/>thread histograms"]
  H --> I["Report min, median, p99,<br/>p99.9, max, sample count"]
```

Why timing from the intended start matters (coordinated omission):

```mermaid
flowchart TB
  subgraph WRONG["Wrong: wait for each reply before sending the next"]
    W1["A stall of 1 ms happens"] --> W2["Only ONE request is delayed"] --> W3["The stall barely shows in the percentiles"]
  end
  subgraph RIGHT["Right: a fixed schedule of intended send times"]
    R1["A stall of 1 ms happens"] --> R2["Every request that should have<br/>been sent during it counts as late"] --> R3["The stall shows up honestly"]
  end
```

## Testing
- Oracle: sort all samples and take exact percentiles; histogram output must match within its stated relative error.
- Edge cases: empty histogram, one sample, values at bucket edges, maximum value, merging empty histograms.
- Mutation checks: break bucket boundaries and the merge step, confirm tests fail.
- Clock check: the cycle-counter time must agree with the OS clock over a long interval.

## Known risks
- WSL2 and laptop power management add jitter; the native Windows cross-check quantifies it.
- Turbo boost changes clock speed during runs; reported as run-to-run spread.

## Measured result
Machine: Ryzen 5 5600H laptop, WSL2 (Ubuntu 24.04, GCC 13) and native Windows (MinGW GCC 16.2). All numbers measured, one pinned core.

Tests: 22 cases pass with GCC 13, Clang 18, ASan + UBSan, and natively on Windows. 13 mutants of the timing code (9 histogram, 2 clock, 2 runner) were all caught.

Clock:

| | WSL2 | Windows native |
|---|---|---|
| Cycle counter used (invariant TSC reported) | yes | yes |
| Clock read overhead, median | 9 ns | 10 ns |
| Drift against the OS clock over 1 s | +4.0 ppm | +2.2 ppm |
| Histogram record() | 1.37 ns | 1.71 ns |
| Cycle counter rate as calibrated | 3.593 GHz | 3.294 GHz |

The counter rate differs between environments, which is why it is calibrated against the OS clock at startup and never assumed.

Jitter, 3 runs of 20 million back-to-back clock reads each (about 0.3 s per run), pinned to core 2:

| | WSL2 | Windows native |
|---|---|---|
| Median gap | 18 ns | 20 ns |
| p99.9 gap | 19 ns | 21 to 31 ns |
| Largest gap | 59 to 463 us | 96 to 325 us |
| Gaps over 10 us (per run) | 26 to 62 | 69 to 259 |
| Gaps over 100 us (per run) | 0 to 2 | 0 to 8 |

Reading: in this test WSL2 showed no extra jitter compared with native Windows. The rare gaps of tens of microseconds to half a millisecond are most likely OS interrupts and scheduling, and they set the floor for every later latency tail. Limits: three short runs, power plan and background load not controlled beyond a quiet machine, so treat the exact counts as indicative.
