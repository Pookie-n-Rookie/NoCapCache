# Transformer model

## In plain words

The tiny AI that reads recent trades of one instrument and guesses what happens next. Like a miniature chatbot where each trade is a word.

Connects to: Uses the cache methods; trained by training-python.

Status: model defined and trained in Python (`training-python/nc_model/model.py`); the C++ forward pass comes in Phase 2.

## Purpose

Read the last trades of one instrument and predict, at every trade, how volatile and how busy the next 20 trades will be. It is deliberately tiny, because the project is about serving thousands of these cheaply, not about winning on accuracy.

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

Input: one token per trade, made of four small categories (price move 17 values, size 16, time gap since the previous trade 12, side 2). Output: two numbers per trade, `log1p(mean |return in bps|)` over the next 20 trades and `log1p(mean gap in ms)` over the next 20 trades, stored standardised and converted back with the mean and standard deviation kept in the weight file.

## Data layout and memory

d=32, 2 layers, 4 heads, feed-forward 64, window of the last 128 trades, 18,722 parameters. Attention uses ALiBi (a penalty that grows with distance, no rotary positions), so the cache can store raw keys. Pre-layer-norm, GELU with the tanh form.

Cache size per instrument at fp32, by arithmetic: 2 layers x 128 trades x 32 values x 2 (key and value) x 4 bytes = 64 KiB. That number is what Phases 3 to 7 try to shrink. The GRU keeps 256 bytes instead.

## Threading model

Not applicable here. One model object serves one instrument at a time; threading starts in Phase 8.

## How it is tested (oracle, differential checks, mutation checks)

Python tests (`training-python/tests/test_model.py`): the model is causal (changing token 20 never changes outputs before 20), the window edge is exact (distance 7 is visible, distance 8 is not), the attention bias values match the ALiBi formula, and parameter counts are pinned. The C++ copy is checked against this model in Phase 2.

## Expected result and what would count as a surprise

Expected: a modest gain over a trivial predictor, since volatility clusters and a short history already says a lot. A surprise would be a large gain, which would suggest leakage; the training tests include a no-future-leak check for that reason.

## Measured result

Test day 2023-06-07, 184 instruments, 4,000 random chunks, scored only where the full 128-trade window exists (R-squared, higher is better):

| | volatility | trade gap |
|---|---|---|
| mean-only predictor | -0.008 | -0.025 |
| persistence baseline | 0.681 | 0.728 |
| transformer | 0.725 | 0.785 |

The transformer beats persistence by about 0.04 to 0.06 R-squared, and the 95% bootstrap interval over chunks excludes zero for both targets. The gain is real but small. See `training-python/ARCHITECTURE.md` for the full table, including the GRU and the split by how busy the instrument is.
