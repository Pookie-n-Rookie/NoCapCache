# Queue comparison: architecture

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
