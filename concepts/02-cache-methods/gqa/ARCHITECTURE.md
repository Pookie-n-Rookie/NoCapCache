# Shared keys and values (GQA)

## In plain words

Several attention heads share one set of notes instead of each keeping their own, so the cache shrinks several times. Optional experiment.

Connects to: Stacks on kv and int8-quant.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

Optional experiment. Four attention heads, shown two ways:

```mermaid
flowchart LR
  subgraph FULL["Standard: each head keeps its own notes"]
    Q1["Head 1"] --> K1["Keys and values 1"]
    Q2["Head 2"] --> K2["Keys and values 2"]
    Q3["Head 3"] --> K3["Keys and values 3"]
    Q4["Head 4"] --> K4["Keys and values 4"]
  end
  subgraph SHARED["Grouped: heads share one set"]
    P1["Head 1"] --> KS["Keys and values, shared"]
    P2["Head 2"] --> KS
    P3["Head 3"] --> KS
    P4["Head 4"] --> KS
  end
```

Four sets of notes become one, so the cache is about four times smaller. The model must be retrained for this, and accuracy may change.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
