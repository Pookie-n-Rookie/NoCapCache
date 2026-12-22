# Core scaling: architecture

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart LR
  A["Workers = 1"] --> R["Pin threads, warm up,<br/>run the same replay"]
  B["Workers = 2 to 5"] --> R
  R --> M["Throughput and tail latency"]
  M --> PL["Plot against the ideal straight line"]
  PL --> EX["Explain the gap:<br/>router limit, shared cache,<br/>uneven instrument load"]
```

A plateau is a legitimate result and gets explained, not hidden.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
