# Queue comparison

## In plain words

The conveyor-belt queue against an ordinary locked queue, under sudden rushes of trades.

Connects to: Tests spsc-queue.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart LR
  LG["Same load generator<br/>steady, then sudden rushes"] --> A["Run with the SPSC queue"]
  LG --> B["Run with a mutex queue"]
  A --> M["Tail latency, drops,<br/>throughput"]
  B --> M
  M --> CMP["Side-by-side histograms"]
```

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
