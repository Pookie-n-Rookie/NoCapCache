# KV cache

## In plain words

Each instrument keeps notes on its last 128 trades, so a new trade needs a quick update instead of re-reading everything. The baseline technique.

Connects to: Base for int8, page pool, eviction and gqa.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart TD
  N["New trade token"] --> KV["Compute its key and value<br/>only for this one trade"]
  KV --> RB
  subgraph RB["Ring buffer for this instrument, last N trades"]
    S1["oldest"] --- S2["..."] --- S3["newest"]
  end
  N --> Q["Compute its query"]
  Q --> ATT["Attention over all<br/>cached keys and values"]
  RB --> ATT
  ATT --> OUT["Layer output"]
```

Without the cache, every new trade would recompute keys and values for all N trades. With it, only the new one is computed. The output must be identical, and that is a test.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
