# NoCapCache

A serving engine for many small streaming models at once, one per trading instrument, built in C++20.

The question it asks: how little memory does each instrument need, and which past trades deserve to be remembered? Along the way it measures speed honestly, including the slowest cases, and reports negative results as plainly as good ones.

## In plain words

A trading firm watches hundreds of things at once, such as many different coins. For each one, a small AI watches the recent trades and makes a quick guess about what comes next.

Each AI keeps notes on recent trades, and across hundreds of instruments those notes add up to more than the CPU's fast memory can hold. This project builds the engine that serves all of them quickly and reliably.

The ideas explored:
- keeping notes so new trades need only a quick update (KV cache)
- writing notes with smaller numbers (int8)
- handing out memory in pages from a shared pool
- keeping the trades that matter and dropping the rest (eviction)
- giving each CPU core its own group of instruments
- passing trades between cores on a conveyor belt that never blocks
- skipping stale updates during a rush

Everything is measured, including the slowest cases, and the results are reported as found.

## Layout
- `concepts/` one folder per idea, grouped by category, each with one ARCHITECTURE.md: a plain-language intro, a diagram and the design
- `web/` is the showcase site (Next.js, static export): animated model and KV-cache walkthroughs, rendered formulas, a memory explorer and the measured charts. `cd web && npm install && npm run dev`, or `npm run build` for a static `out/` folder. `npm run sync` copies the measured result files into the site; no number is typed by hand
- `concepts/06-showcase/dashboard.html` is the dashboard: one self-contained page, open it in a browser (no server)
- `docs/` system design and glossary, plus final results
- `tools/` data download and chart scripts
- `data/` local only, never committed

## Data
Binance public market data from data.binance.vision: USD-M futures aggregated trades for 184 instruments, 2023-06-01 to 2023-06-07. It is downloaded locally by the scripts in `tools/`. Raw and converted data files are never committed or redistributed.

The data is provided by Binance under CC BY-NC-SA 4.0 and the Binance Vision dataset terms. Results, charts and anything derived from it are shared here with attribution to Binance Vision, under the same non-commercial licence. This project is for learning and is not affiliated with or endorsed by Binance.

## Progress

Tick a box when the task is done and checked.

### Setup
- [x] Repository and directory structure
- [x] System architecture with diagrams (`docs/ARCHITECTURE.md`)
- [x] One diagram per concept
- [x] Check the data site: instrument list, file sizes, real column layout
- [x] Confirm the build setup in WSL2 (compiler, CMake, sanitizers)

### Phase 0: foundations
- [x] Timing harness: clock, histogram, coordinated-omission handling, tests
- [x] Data pipeline: download with checksums, convert to binary, k-way merge, tests
- [x] Reference oracle helpers and the differential-test setup
- [x] Native Windows cross-check of timing noise

### Phase 1: the model
- [x] Token definition and bucket edges
- [x] Train the transformer and the GRU in Python on earlier days
- [x] Evaluate on later days against a trivial baseline
- [x] Weight format and the export and load round trip

### Phase 2: single-instrument engine
- [x] C++ forward pass with AVX2, no cache
- [x] Parity with the Python model within the stated tolerance

### Phase 3: KV cache
- [x] Sliding-window cache, output identical to full recompute
- [x] Speedup measured

### Phase 4: int8 cache
- [x] Quantized keys and values
- [x] Accuracy drift against memory saved

### Phase 5: page pool
- [x] Fixed-size pages from a shared pool
- [x] Waste and instruments per GB against fixed blocks

### Phase 6: market-aware eviction
- [x] Importance scoring against most-recent
- [x] Prediction quality at equal cache size, including a null result if any

### Phase 7: many instruments
- [x] Latency against instrument count (the cache-cliff chart) for every cache method
- [x] Synthetic scale-up to 1,000 and 5,000 instruments, for speed and memory only

### Phase 8: threading
- [x] SPSC queue with ThreadSanitizer clean
- [x] Router, sharding and core pinning
- [x] False-sharing before and after
- [x] Scaling from 1 to 5 workers

### Phase 9: bursts
- [x] Conflation of stale events
- [x] Tail latency and staleness under bursts, conflation on and off
- [x] SPSC against a mutex queue

### Phase 10: optional
- [x] Shared keys and values (GQA), retrain and stack with int8

### Phase 11: showcase UI (built last)
- [x] Engine writes a metrics stream that never blocks the hot path
- [x] Local dashboard: latency percentiles, memory per instrument, cache-cliff chart, staleness under bursts
- [ ] 60 to 90 second screen recording (made by the project owner); the README headline chart is done: `concepts/06-showcase/headline.png`

### Phase 12: write-up
- [ ] Ablation table and the headline chart
- [ ] Honest limits and negative results
- [ ] Short comparison with public industry practice
- [ ] Final README with measured numbers only

## What did not improve, and known limits

Measured results that were negative or small, kept here so the good numbers are not read alone.

- **Smarter eviction did not beat "keep the latest trades".** Every importance policy (by size, price move, pause, or what the model attended to) scored below plain recency at every cache size. Recency with 64 trades scored R-squared 0.7223 (volatility) and 0.7750 (gap) against 0.7269 and 0.7794 for the full 128.
- **Shared keys and values (GQA) did not improve quality.** Cache memory fell by 2x and 4x (6,144 bytes per instrument with int8 and one shared head, against 65,536), and quality stayed within about 0.004 R-squared of the ordinary model. Each variant was trained once, so differences of a few thousandths may be training luck. Only a tiny model (head size 8) on one test day was tried.
- **Dropping stale trades (conflation) costs accuracy.** Keeping every second trade lost about 0.006 to 0.010 R-squared on volatility and 0.019 to 0.026 on the gap target, and the loss grows with more dropping. The burst benchmark replays real timestamps compressed in time, so its 33 to 44 percent drop rates describe a market about 360 times busier than the real day. At real speed conflation would almost never trigger.
- **Threads scale less than the core count.** With 5 workers, hash assignment gave 2.7 to 2.9 times the single-worker throughput and round robin 2.3 to 2.5 times. Balanced assignment reached 3.5 to 4.5 times. The busiest instrument holds 15.9 percent of all trades, so sharding by instrument alone cannot exceed about 6.3 times. Per-trade processing time also rose from 3.5 to 4.6 microseconds at 5 workers; the cause was not tested.
- **The lock-free queue did not improve latency for this model.** It moved 8 times more items per second than a mutex queue when there was no work, but with 3 microseconds of model work per item the median and tail latencies were the same.
- **False sharing in the queue was small.** Padding the queue indices gained 15 percent; the 24 times gain (45.1 against 1.91 ns per increment) was in the isolated counter test.
- **Tail latency is noisy.** The 99th percentile swung from 0.06 to 137 ms across identical runs, and single-worker speed drifted between sessions (about 265,000 to 181,000 trades per second). Treat tail numbers as machine noise and compare only medians and repeated runs.
- **Not done yet:** training with several seeds, more test days, a faster int8 kernel, live rebalancing of instruments between workers, the cache-cliff benchmark with the grouped models, and a native Windows build (only WSL2 Ubuntu was used).
