# GRU baseline: architecture

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

The GRU keeps one fixed-size summary instead of a growing list of notes.

```mermaid
flowchart LR
  T["Token"] --> EM["Embeddings"]
  EM --> G["GRU cell"]
  H0["Previous summary<br/>fixed size"] --> G
  G --> H1["New summary<br/>same fixed size"]
  H1 --> HD["Output head"] --> PR["Prediction"]
  H1 -.->|"stored for the next trade"| H0
```

Memory per instrument stays constant here, while the transformer's cache grows up to its window. The comparison shows what the extra memory buys.

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
