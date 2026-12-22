# int8 quantization

## In plain words

Write the notes with small whole numbers instead of long decimals. Smaller notes, more of them fit in fast memory, at a small cost in accuracy.

Connects to: Stacks on kv.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart LR
  F["Key or value vector<br/>32-bit floats"] --> SC["Find a scale<br/>from the largest value"]
  SC --> RD["Round each value<br/>to an 8-bit integer"]
  RD --> ST[("Stored: 8-bit integers<br/>plus one scale")]
  ST --> US["At attention time:<br/>integer math, then multiply<br/>by the scale"]
  US --> ER["Measure the error<br/>against the float result"]
```

The scale granularity (per vector or per head) is an experiment, not a fixed choice.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
