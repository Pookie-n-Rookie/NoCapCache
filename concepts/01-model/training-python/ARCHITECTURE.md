# Training (Python)

## In plain words

Where the model learns, using earlier days of data and testing on later days so the results are honest.

Connects to: Produces the weights file the C++ engine loads.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart LR
  RAW["Converted trade files<br/>from the data pipeline"] --> SEQ["Build token sequences<br/>with the 128-trade window"]
  SEQ --> SPL{"Split by day"}
  SPL -->|"earlier days"| TR["Train transformer and GRU"]
  SPL -->|"later days"| EV["Evaluate against the<br/>trivial baseline"]
  TR --> EV
  EV --> REP["Honest report<br/>even if only slightly above chance"]
  TR --> EXP["Export weights and bucket edges<br/>in the weight format"]
```

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
