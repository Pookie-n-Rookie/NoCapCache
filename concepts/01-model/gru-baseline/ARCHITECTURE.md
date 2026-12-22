# GRU baseline

## In plain words

A smaller, simpler kind of memory model used as a fair comparison, to show where the transformer's bigger memory pays off and where it does not.

Connects to: Compared against the transformer.

Status: trained in Python (`training-python/nc_model/model.py`); no C++ version yet, it is only a comparison point.

## Purpose

A fixed-size-memory comparison. If a model that keeps 256 bytes per instrument predicts as well as one that keeps 64 KiB, the cache work in later phases is solving a problem the model did not need to have. This baseline exists to keep the project honest about that.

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

Same input tokens and same two outputs as the transformer. One embedding layer, one GRU layer with 64 hidden units, one linear head.

## Data layout and memory

20,450 parameters (transformer: 18,722), so the comparison is roughly parameter-matched. State per instrument: 64 floats = 256 bytes, constant however long the history.

## Threading model

Not applicable.

## How it is tested (oracle, differential checks, mutation checks)

Causality and export-name tests live in `training-python/tests/test_model.py`; the exported tensor names are checked against what the C++ loader expects.

## Expected result and what would count as a surprise

Expected: close to the transformer on short-horizon targets like these. A surprise would be the GRU clearly winning, which would weaken the case for caching at all.

## Measured result

The GRU is slightly ahead of the transformer on this task:

| | volatility | trade gap |
|---|---|---|
| transformer | 0.725 | 0.785 |
| GRU | 0.728 | 0.792 |

The difference (GRU minus transformer) is +0.000 to +0.007 for volatility and +0.006 to +0.009 for the gap (95% bootstrap). That is small but not zero, and it is on the GRU's side. This is a negative result for the transformer and it stays in the write-up: on this task, with these 20-trade horizons, a 256-byte state is already enough. What the cache work can still show is how little memory the transformer needs for the same accuracy, not that the transformer is better.
