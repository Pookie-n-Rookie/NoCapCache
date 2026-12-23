# System architecture

Status: built. This page is the original design; numbers marked "to measure" were open questions then, and the measured results are in each concept's ARCHITECTURE.md. One difference from this design: there is no collector thread or output queue; each worker keeps its own outputs and timings, and an optional writer thread drains a metrics ring (see the showcase page). Diagrams are Mermaid and render on GitHub.

## 1. Goal and non-goals

Goal: serve one small transformer to many instruments at once, with a small memory footprint per instrument and stable tail latency.

Non-goals: making money, order execution, order books, kernel bypass, GPUs on the hot path.

The core question: how little memory does each instrument need, and which past trades deserve it?

## 2. The big picture

```mermaid
flowchart LR
  SRC["Replay source<br/>trade files or synthetic scale-up"] --> RT["Router thread<br/>finds the owner worker<br/>by a fixed hash"]
  RT -->|"SPSC queue 1"| W1["Worker 1<br/>owns a group of instruments"]
  RT -->|"SPSC queue 2"| W2["Worker 2"]
  RT -->|"SPSC queue N"| WN["Worker N"]
  W1 -->|"SPSC output queue"| COL["Collector thread<br/>histograms and staleness"]
  W2 --> COL
  WN --> COL
  COL --> RES["Results<br/>charts and tables"]
```

- **Replay source:** reads time-ordered trade events from files. A live feed would replace only this box.
- **Router:** one thread. Pushes each event onto the queue of the worker that owns that instrument. It never waits (section 8).
- **Workers:** each owns a fixed group of instruments and everything about them. No data is shared between workers, so no locks.
- **Collector:** one thread, off the workers' cores, building the latency histograms.

## 3. What one worker does with one event

```mermaid
flowchart TD
  Q["Pop from input queue"] --> C{"Newer event waiting<br/>for the same instrument<br/>and conflation on?"}
  C -->|"yes"| S["Skip the older one<br/>and count it"]
  S --> Q
  C -->|"no"| E["Encode the trade<br/>as a small token"]
  E --> A["Append its keys and values<br/>to the instrument's cache pages"]
  A --> F{"Window full?"}
  F -->|"yes"| X["Evict one trade<br/>using the eviction policy"]
  F -->|"no"| M
  X --> M["Attention and feed-forward<br/>over the cached notes"]
  M --> O["Push signal and timestamps<br/>to the output queue"]
```

Token: four small categories made from an event and the previous one for the same instrument: price-change bucket, size bucket, side, time-since-last bucket. Bucket edges are computed in training and saved with the weights, so Python and C++ agree exactly.

## 4. Life of an event, with timestamps

```mermaid
sequenceDiagram
  participant S as Source
  participant R as Router
  participant Q as Worker queue
  participant W as Worker
  participant O as Output queue
  participant C as Collector
  S->>R: event
  Note over R: t0 router read it
  R->>Q: push
  Q->>W: pop
  Note over W: t1 worker dequeued it
  W->>W: encode, update cache, model step
  Note over W: t2 model step done
  W->>O: signal
  O->>C: pop
  Note over C: t3 collector received it
  Note over C: queue delay = t1 - t0<br/>compute = t2 - t1<br/>total = t3 - t0
```

Metrics are always distributions: median, p99, p99.9, max, and the sample count. Staleness is the age of the newest event contained in a signal.

## 5. Threads and cores (Ryzen 5 5600H, 6 cores, 12 threads)

Proposal, to validate by measurement:

```mermaid
flowchart TB
  subgraph CPU["Ryzen 5 5600H"]
    subgraph A["Core 0"]
      R["Router<br/>pinned"]
    end
    subgraph B["Cores 1 to 5"]
      W["One worker per core, pinned<br/>1 to 5 workers in scaling runs"]
    end
    subgraph D["Spare hardware thread"]
      L["Collector"]
    end
  end
  R -. "SPSC queues" .-> W
  W -. "SPSC queues" .-> L
```

- Hot threads are pinned so the scheduler does not move them.
- A 6th worker would share a core with the router, so it is a separate, labelled experiment.
- Laptop caveats: plug in, high-performance power plan, discard warm-up, report the spread of repeated runs.

## 6. Memory map

```mermaid
flowchart LR
  subgraph SH["Shared, read-only"]
    WT["Model weights<br/>under 100,000 numbers"]
  end
  subgraph OWN["Owned by exactly one worker"]
    IT["Instrument table<br/>one cache-line struct each"]
    PL["Page list per instrument"]
    POOL["Page pool<br/>fixed-size pages, reused"]
    SC["Scratch buffers"]
  end
  IT --> PL --> POOL
  WT -.->|"read only"| SC
```

- **Weights:** one copy, small enough to sit in each core's fast cache (to measure).
- **Instrument table:** a small struct padded to a full cache line: page list, window position, last event, counters.
- **Pages:** fixed-size blocks holding the saved notes for a fixed number of trades, taken from a pool owned by one worker. Never allocated or freed while processing, only reused.
- Allocation is allowed only at startup.

## 7. Cache design: independent, stackable axes

```mermaid
flowchart TB
  KV["kv<br/>baseline: notes for the last N trades"]
  KV --> P["page-pool<br/>who gets how much memory"]
  KV --> EV["eviction<br/>which trades stay"]
  KV --> G["gqa, optional<br/>how many heads share one set of notes"]
  KV --> Q8["int8-quant<br/>bits per stored value"]
  P --> OUT["Result: memory per instrument,<br/>latency, prediction quality"]
  EV --> OUT
  G --> OUT
  Q8 --> OUT
```

Each axis is one module with one job, chosen at compile time with templates, so the hot path has no virtual calls. Every combination must pass the same correctness tests against the oracle, with tolerances set per combination.

## 8. Overload behaviour

```mermaid
flowchart TD
  A["Router has an event"] --> B{"Worker queue full?"}
  B -->|"yes"| D["Never wait:<br/>count a drop and move on"]
  B -->|"no"| C["Push to the queue"]
  C --> E{"Conflation on and a newer<br/>event already waiting?"}
  E -->|"yes"| F["Worker skips the older one,<br/>counts it"]
  E -->|"no"| G["Process normally"]
```

- Queues are bounded.
- A run with drops is reported with its drop count, never presented as a clean run.

## 9. Determinism

- Per instrument, events are processed in order and state is isolated, so results for an instrument must be identical whether 1 or 5 workers run. This is a test.
- Conflation and drops change results by design. Those runs are compared on staleness and latency, not exactness.
- Synthetic scale-up uses fixed seeds.

## 10. How the pieces are tested

```mermaid
flowchart LR
  IN["Same inputs<br/>fixed-seed random and real recorded streams"] --> FAST["Fast version"]
  IN --> ORA["Oracle<br/>simple and slow"]
  FAST --> CMP{"Equal within<br/>the stated tolerance?"}
  ORA --> CMP
  CMP -->|"yes"| MUT["Mutation check:<br/>break the code on purpose,<br/>a test must fail"]
  CMP -->|"no"| INV["Investigate before changing anything"]
```

- ThreadSanitizer on every concurrent component; AddressSanitizer and Clang builds on the rest.

## 11. Measurement approach

- One timing harness for everything.
- Pinned threads, warm-up discarded, repeated runs, spread reported.
- Native Windows cross-check of key results to show how much WSL2 adds.
- Negative results stay in.

## 12. Build order

```mermaid
flowchart LR
  P0["0 Data and<br/>timing harness"] --> P1["1 Train model<br/>in Python"]
  P1 --> P2["2 Single-instrument<br/>engine"]
  P2 --> P3["3 KV cache"]
  P3 --> P4["4 int8"]
  P4 --> P5["5 Page pool"]
  P5 --> P6["6 Eviction"]
  P6 --> P7["7 Many instruments<br/>cache-cliff chart"]
  P7 --> P8["8 Threading"]
  P8 --> P9["9 Bursts"]
  P9 --> P10["10 GQA, optional"]
  P10 --> P11["11 Write-up"]
```

## 13. Decisions still open

- exact instrument list and count: settled for now, 184 instruments for 2023-06-01 to 2023-06-07
- CPU or the RTX 3050 for training
- fixed page size and window length (set by experiment)
- whether the optional GQA phase happens
