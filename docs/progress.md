# Progress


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
- [ ] Short comparison with public industry practice
- [ ] Final README with measured numbers only
