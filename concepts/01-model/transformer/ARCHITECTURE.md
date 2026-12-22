# Transformer model

## In plain words

The tiny AI that reads recent trades of one instrument and guesses what happens next. Like a miniature chatbot where each trade is a word.

Connects to: Uses the cache methods; trained by training-python.

Status: not built.

Written before the code, updated afterwards with measured numbers only.

## Purpose
## Diagram

One step of the model for one instrument. The cached notes come from the cache modules.

```mermaid
flowchart LR
  T["Token<br/>4 small categories"] --> EM["Embeddings<br/>looked up and summed"]
  EM --> B1
  subgraph B1["Block 1 and Block 2, same shape"]
    AT["Attention<br/>new query against<br/>cached keys and values"] --> N1["Add and normalise"] --> MLP["Small feed-forward layer"] --> N2["Add and normalise"]
  end
  B1 --> HD["Output head"]
  HD --> PR["Prediction<br/>short-term volatility or trade intensity"]
  CACHE[("Cached keys and values<br/>from the cache modules")] -.-> AT
```

## Interfaces
## Data layout and memory
## Threading model
## How it is tested (oracle, differential checks, mutation checks)
## Expected result and what would count as a surprise
## Measured result
