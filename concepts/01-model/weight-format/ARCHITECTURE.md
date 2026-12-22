# Weight format

## In plain words

A simple binary file layout for the model's numbers, so Python can save them and C++ can load them exactly.

Connects to: Bridge between training and the engine.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

```mermaid
flowchart LR
  PY["Python training<br/>writes the file"] --> F
  subgraph F["Weight file, fixed layout"]
    H["Header<br/>magic number, version,<br/>sizes of every layer"] --> BK["Bucket edges<br/>for the 4 token categories"] --> TS["Tensors in a fixed order,<br/>aligned for fast loading"] --> CK["Checksum"]
  end
  F --> CP["C++ loader<br/>checks version and checksum,<br/>then maps the numbers"]
  F --> OR["Python reader<br/>used by tests to confirm<br/>the round trip is exact"]
```

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
