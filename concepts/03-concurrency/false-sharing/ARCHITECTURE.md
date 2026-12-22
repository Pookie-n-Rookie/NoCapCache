# False sharing

## In plain words

A hidden slowdown where two cores fight over the same cache line. Measured before and after fixing it with padding.

Connects to: Affects queues and worker state.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart TB
  subgraph BAD["Before: two counters on the same 64-byte cache line"]
    L1["Cache line: counter A + counter B"]
    C1["Core 1 updates A"] --> L1
    C2["Core 2 updates B"] --> L1
    L1 --> SL["The line bounces between cores,<br/>both slow down"]
  end
  subgraph GOOD["After: padding puts each counter on its own line"]
    LA["Cache line: counter A"]
    LB["Cache line: counter B"]
    D1["Core 1 updates A"] --> LA
    D2["Core 2 updates B"] --> LB
    LA --> FA["No fighting"]
    LB --> FA
  end
```

Measured before and after, so the fix is shown to matter, not assumed.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
