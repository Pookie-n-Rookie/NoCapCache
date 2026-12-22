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
- [ ] Shared keys and values (GQA), retrain and stack with int8

### Phase 11: showcase UI (built last)
- [ ] Engine writes a metrics stream that never blocks the hot path
- [ ] Local dashboard: latency percentiles, memory per instrument, cache-cliff chart, staleness under bursts
- [ ] 60 to 90 second screen recording and the README headline chart

### Phase 12: write-up
- [ ] Ablation table and the headline chart
- [ ] Honest limits and negative results
- [ ] Short comparison with public industry practice
- [ ] Final README with measured numbers only
