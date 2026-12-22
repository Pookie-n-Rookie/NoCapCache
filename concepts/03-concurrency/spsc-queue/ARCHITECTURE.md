# SPSC queue

## In plain words

A one-writer, one-reader conveyor belt between two threads that never makes either wait. Used to hand trades to the right worker.

Connects to: Connects the router to every worker.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
sequenceDiagram
  participant P as Producer thread
  participant R as Ring buffer
  participant C as Consumer thread
  P->>R: write the item into the next slot
  P->>R: publish by moving the tail index (release)
  C->>R: read the tail index (acquire)
  C->>R: read the item from its slot
  C->>R: free the slot by moving the head index
  Note over P,C: Exactly one writer and one reader.<br/>Head and tail live on separate cache lines.<br/>No locks, no waiting.
```

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
