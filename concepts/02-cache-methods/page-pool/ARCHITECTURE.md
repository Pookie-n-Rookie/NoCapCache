# Page pool

## In plain words

Memory is handed out in fixed-size pages from one shared pool. Busy instruments get more pages and quiet ones fewer, with no waste and no allocation on the hot path.

Connects to: Holds the kv cache memory.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart LR
  subgraph INST["Instruments owned by one worker"]
    A["Instrument A<br/>busy"] --> PA["Pages: 1 2 3 4"]
    B["Instrument B<br/>quiet"] --> PB["Pages: 5"]
  end
  PA --> POOL
  PB --> POOL
  subgraph POOL["Page pool, allocated once at startup"]
    USED["Pages in use"]
    FREE["Free list<br/>pages ready to reuse"]
  end
  FREE -->|"instrument needs a page"| USED
  USED -->|"page emptied by eviction<br/>or instrument goes idle"| FREE
```

Pages are never allocated or freed during processing. If the free list is empty, the policy decides what to do (evict, or refuse and count it).

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
