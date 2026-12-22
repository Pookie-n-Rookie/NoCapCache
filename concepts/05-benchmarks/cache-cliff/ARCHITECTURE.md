# Cache-cliff benchmark

## In plain words

The headline chart: how latency grows as the number of active instruments grows and the notes stop fitting in fast memory.

Connects to: Compares every cache method.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart TD
  S["Sweep the number of active instruments<br/>1, 10, 50, 100, 300, 1000, 5000"] --> BU["Build that many instruments<br/>real streams, then scaled-up replay"]
  BU --> RUN["Run the same replay<br/>for each cache method"]
  RUN --> M["Measure per-step latency<br/>median, p99, p99.9"]
  M --> PL["Plot latency against instrument count<br/>one line per method"]
  PL --> RD["Read where each line steps up<br/>as notes outgrow fast cache"]
```

Methods compared: plain, int8, page pool, eviction, and combinations. Scaled-up runs are for speed and memory only, never for prediction quality.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
