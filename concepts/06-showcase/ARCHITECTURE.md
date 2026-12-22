# Metrics stream and dashboard

## In plain words

While the engine answers trades, it can report how it is doing without ever slowing down to do so. Every worker drops a small note into its own mailbox every few thousand trades (how many trades, how long answers took, how long the queue is). A separate thread empties the mailboxes into a text file, one line per note. If nobody empties a mailbox, the worker throws the note away and carries on. The dashboard is a single web page that reads those lines and draws them next to the project's other measured results: memory per instrument, the cache cliff and behaviour under bursts.

Connects to: reads from the sharded server (`concepts/03-concurrency/sharding-pinning`) and from the results of the cache-cliff, burst and shared-keys studies.

Status: done, except the screen recording, which the project owner makes. Code: `include/nc/metrics.hpp` and the hooks in `shard_server.hpp` (`concepts/03-concurrency/sharding-pinning`), the overhead benchmark in `concepts/06-showcase/metrics-stream`, the page builder in `concepts/06-showcase/dashboard`, and the `--metrics` option of `burst_bench`.

## Purpose

Show the system working with real numbers, and prove that watching it costs (almost) nothing: the worker must never wait for the reader, never allocate and never take a lock.

## Diagram

```mermaid
flowchart LR
  R["Router thread"] -->|"trades"| Q["One queue per worker"]
  Q --> W["Worker: answers trades"]
  W -->|"every N trades: one small sample"| M["Worker's own ring (fixed size)"]
  M -->|"ring full: sample dropped, counter bumped"| X["lost counter"]
  M --> WR["Writer thread (not pinned)"]
  WR --> F["metrics_stream.jsonl<br/>one JSON line per sample"]
  F --> B["build_dashboard.py"]
  C["cliff, burst and shared-key results"] --> B
  B --> D["dashboard.html<br/>one self-contained page"]
  F -.->|"or pick another stream in the page"| D
```

## Interfaces

- `ServerConfig::metrics_every` (0 = off, the default) and `metrics_capacity` (ring size, default 1,024 samples per worker). Needs `measure` (the step timers) on.
- `ShardServer::poll_metrics(worker, sample)` takes the oldest waiting sample; `metrics_lost(worker)` counts thrown-away samples.
- `MetricsWriter<Server>` empties the rings from its own thread into a file (`start`, `stop`, `lines`); `metric_json()` formats one line.
- A line holds: run label, worker, time, queue length, trades handled, answered and dropped so far, trades in the window, and the window's step and end-to-end 50th and 99th percentiles and maximum, plus the lost-sample count. All times are nanoseconds in the file.
- `burst_bench ... --metrics FILE [--metrics-every N]` writes the stream of the first repetition of each load and conflation setting.
- The page: `python concepts/06-showcase/dashboard/src/build_dashboard.py` rebuilds `dashboard.html` from the files in the repository (no number is typed into the builder); `src/headline_chart.py` draws `headline.png`. The page loads another stream with its file picker.

## Data layout and memory

A sample is 104 bytes. Each worker's ring holds `metrics_capacity` of them (about 106 KB at the default 1,024). The window percentiles come from two small histograms the worker already knows how to fill; they are emptied after each sample. With the stream off, a worker does one extra test per trade and nothing else.

## Threading model

Each ring has one producer (its worker) and one consumer (the single writer thread), the same lock-free queue as the trade queues. The worker's only reaction to a full ring is `lost++`. The writer wakes every 20 ms; it is not pinned to a core. The dashboard needs no server and no network: the data is inside the HTML file.

## How it is tested (oracle, differential checks, mutation checks)

- 8 new shard test cases (35 in all): sample counts and window sizes add up to what the worker did; a full ring loses samples and `finish()` still returns (it would hang if the worker waited); lost counts are per worker; off by default and off when the timers are off; windows start empty (the maximum can fall again, and a window's median is above the previous window's maximum); conflation drops are counted (answered + dropped = handled in every sample); the JSON line is checked character for character; the writer writes one line per sample to a real file and refuses an unwritable path.
- 9 Python tests for the page builder: medians over repetitions, the engine's own byte counts, the headline numbers (which load they use), a refused broken stream, a data string cannot close the script tag, the recorded stream has every field.
- Mutation checks: 18 mutants of the stream code (wrong window, no last window, lost not counted, worker waits on a full ring, wrong fields, wrong worker, wrong units, writer misses the final drain or a worker) were run. 13 died at once; 5 survived, so 3 tests were added, and then the 5 and one extra variant all died. 7 mutants of the page builder all died, after 3 tests were added for the ones that first survived. One extra builder mutant (a looser byte-count pattern) was dropped because it matches the same text.
- ThreadSanitizer, AddressSanitizer and UndefinedBehaviorSanitizer on the shard tests (35 cases each), and Clang 18; `ctest` 10 of 10 on three repeats.
- The page was rendered in a headless browser and looked at (dark scheme; the light scheme was not rendered).

## Expected result and what would count as a surprise

Expected: a slow stream (one sample per thousands of trades) costs nothing measurable; a very fast one costs something because each sample takes a few microseconds to build. A surprise would be the stream slowing the worker even at a slow rate, or a full ring ever delaying it.

## Measured result

Saturated throughput of one pinned worker, 1,500,000 random trades, 7 repetitions in rotation, median (`metrics_overhead.csv`):

| Stream | Trades per second | Against off | Samples written | Lost |
|---|---|---|---|---|
| off | 257,978 | 0 | 0 | 0 |
| every 4,096 trades | 264,878 | +2.7% | 367 | 0 |
| every 256 trades | 249,098 | -3.4% | 5,860 | 0 |
| every 16 trades | 175,471 | -32.0% | 93,750 | 0 |

- Every 4,096 trades (the setting used for the recorded stream) is indistinguishable from off: the runs of the two settings overlap (231,190 to 270,301 against 252,372 to 266,302 trades per second). The +2.7% is noise, not a speedup.
- Every 256 trades is about 3% slower, and the ranges overlap, so it is at most a small cost.
- Every 16 trades costs a third of the throughput. Which part (emptying and reading the histograms, building the sample, or the writer thread) was not measured. A stream that fast is not what it is for.
- No sample was ever lost in these runs because the writer kept up; the full-ring behaviour is covered by the test, not by this benchmark.
- Not measured: the cost on several workers at once, and the effect on tail latency (tails are noisy on this machine, see the README).

The recorded stream (`dashboard/metrics_stream.jsonl`, 1,152 lines) comes from one burst run on the busiest 10 minutes of the test day, 4 workers, at loads 0.5, 0.8, 1.0 and 1.3 with conflation off and on. The numbers on the page for memory, the cache cliff and bursts come from the earlier committed result files, not from that run, so the page's burst panel (median of 5 repetitions) and its stream panel (one repetition, a later session) can differ a little.
