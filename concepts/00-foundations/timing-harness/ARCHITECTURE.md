# Timing harness: architecture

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

## Testing
- Oracle: sort all samples and take exact percentiles; histogram output must match within its stated relative error.
- Edge cases: empty histogram, one sample, values at bucket edges, maximum value, merging empty histograms.
- Mutation checks: break bucket boundaries and the merge step, confirm tests fail.
- Clock check: the cycle-counter time must agree with the OS clock over a long interval.

## Known risks
- WSL2 and laptop power management add jitter; the native Windows cross-check quantifies it.
- Turbo boost changes clock speed during runs; reported as run-to-run spread.

## Measured result
(empty until built)
