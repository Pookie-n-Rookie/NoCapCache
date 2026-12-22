# Conflation

## In plain words

When a rush of trades arrives, skip older updates for an instrument if a newer one is already waiting, because stale news is worthless.

Connects to: Sits between the queue and the model.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart LR
  Q["Waiting in the queue:<br/>A1, B1, A2, A3"] --> G["Group by instrument"]
  G --> KL["Keep only the newest<br/>for each instrument"]
  KL --> PR["Process A3 and B1"]
  G --> SK["Skipped: A1, A2<br/>counted and reported"]
```

Old news is worthless, so skipping it lowers the delay for the news that matters. The cost is that skipped trades are never seen by the model, so results are compared on staleness, not exactness.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
