# Sharding and core pinning

## In plain words

Each CPU core owns a fixed group of instruments, so its notes are never shared and no locks are needed.

Connects to: Uses the spsc-queue.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart LR
  E["Event with instrument id"] --> H["Fixed hash of the id"]
  H --> O{"Owner worker"}
  O --> W1["Worker 1<br/>pinned to core 1"]
  O --> W2["Worker 2<br/>pinned to core 2"]
  O --> W3["Worker 3<br/>pinned to core 3"]
  W1 --> S1[("Its own instruments,<br/>pages and counters")]
  W2 --> S2[("Its own instruments,<br/>pages and counters")]
  W3 --> S3[("Its own instruments,<br/>pages and counters")]
```

An instrument always goes to the same worker, so its events stay in order and its notes stay in that core's cache. Nothing is shared, so nothing needs a lock.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
