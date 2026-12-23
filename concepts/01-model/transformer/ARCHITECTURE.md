# Transformer model

## In plain words

The tiny AI that reads recent trades of one instrument and guesses what happens next. Like a miniature chatbot where each trade is a word.

Connects to: Uses the cache methods; trained by training-python.

Status: done for Phase 2: Python model plus a C++ forward pass (reference and AVX2) that matches it. The KV cache that came later has its own page (`02-cache-methods/kv`).

## Purpose

Read the last trades of one instrument and predict, at every trade, how volatile and how busy the next 20 trades will be. It is deliberately tiny, because the project is about serving thousands of these cheaply, not about winning on accuracy.

## Diagram

One step of the model for one instrument. The cached notes come from the cache modules.

```mermaid
flowchart LR
  T["Token<br/>4 small categories"] --> EM["Embeddings<br/>looked up and summed"]
  EM --> B1
  subgraph B1["Block 1 and Block 2, same shape"]
    N1["Normalise"] --> AT["Attention<br/>new query against<br/>cached keys and values"] --> A1["Add"] --> N2["Normalise"] --> MLP["Small feed-forward layer"] --> A2["Add"]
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

C++ (`include/nc/engine.hpp`): `Engine::init(weights, max_len)`, then `forward_all(impl, tokens, L, out)` for every position and `predict_last(impl, tokens, L, out)` for the newest one. `impl` is `Reference` (double precision, plain loops, easy to read) or `Avx2` (float, 8 lanes, fused multiply-add). Without a cache, every call re-runs the whole context. `predict_last` skips the last layer's work for older positions and returns exactly the same bits as the last row of `forward_all`.

How the fast path is laid out: weight matrices are stored transposed so a matrix-vector product is a broadcast and a fused multiply-add across 8 outputs with the sums kept in registers (no horizontal adds); keys are stored transposed per head so one broadcast query value scores 8 positions at once; `exp` is a vectorised polynomial and GELU is computed as `x / (1 + exp(-2z))`. Only `engine_avx2.cpp` is compiled with AVX2, and the engine checks the CPU before using it.

## Threading model

Not applicable here. One model object serves one instrument at a time; threading starts in Phase 8.

## How it is tested (oracle, differential checks, mutation checks)

C++ engine (`tests/engine_tests.cpp`, 52 cases in all; the first 10 are the no-cache engine, the rest are described in the cache, int8, page pool and eviction documents): AVX2 against the double-precision reference on five model shapes and eleven context lengths (1 to 300, including every awkward size around multiples of 8); `predict_last` equal to the last row of `forward_all` bit for bit; no output depends on a later token; the window edge is exact (one-layer model: distance window-1 changes the output, distance window changes nothing); zero weights give exactly the head bias; scratch memory left by a long call does not leak into a short one; bad input (empty, too long, unknown token value, null pointers) is refused and writes nothing; unservable models are refused at init; vector `exp` and GELU accuracy on their own.

Independent oracle: `training-python/parity_fixture.py` records PyTorch outputs, and `nc_parity` compares the C++ engine with them (six random models of different shapes plus the trained model on 40 real test-day chunks of 256 trades).

Mutation check: 39 deliberate bugs across the AVX2 file, the engine and the reference. 38 are caught (by the unit tests or by the PyTorch comparison). The one survivor (masked attention lanes not forced to exactly zero) is equivalent: the leftover value is about 1e-38.

Sanitizers and compilers: tests and parity also pass under AddressSanitizer, UndefinedBehaviorSanitizer and Clang 18 with no warnings.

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

The C++ engine reproduces the Python model, measured by `nc_parity` in standardised output units (the outputs are roughly of size 1 to 8):

| model | max difference, AVX2 float vs PyTorch | max difference, reference double vs PyTorch |
|---|---|---|
| trained, 40 test chunks x 256 trades | 9.5e-7 | 7.2e-7 |
| random, five shapes, lengths 1 to 300 | 2e-6 to 7.8e-5 | 1e-6 to 7.6e-5 |

The wider random model (d=64, 3 layers, deliberately large weights) is the worst case at 7.8e-5; the stated tolerance is 1e-4. These are float32 rounding differences, not logic differences.

Latency of one prediction with no cache (closed loop, one pinned core of the Ryzen 5 5600H under WSL2, two runs, clock overhead subtracted):

| context | AVX2 `predict_last` p50 | p99 | p99.9 | reference (double) p50 |
|---|---|---|---|---|
| 32 trades | 28 to 39 us | 48 to 70 us | 79 to 150 us | 0.41 to 0.59 ms |
| 128 trades | 160 to 162 us | 252 to 266 us | 409 to 423 us | 2.8 to 3.2 ms |
| 256 trades | 405 to 406 us | 777 to 848 us | 2.9 to 10 ms | 7.3 to 7.4 ms |

So the fast path is about 17 to 20 times faster than the plain reference at 128 trades, and one core can do about 6,000 predictions a second per instrument stream. That is the cost the cache in Phase 3 is meant to remove: each new trade recomputes 128 trades of work to learn about one. The 32-trade row differed between the two runs by about 10 us, so treat small-context numbers as rough. The tail (p99.9 and max) includes whatever else WSL2 and Windows did during the run; the 256-trade p99.9 spikes are an example. These figures are one machine and a small sample (300 to 3,000 calls per row).

The transformer beats persistence by about 0.04 to 0.06 R-squared, and the 95% bootstrap interval over chunks excludes zero for both targets. The gain is real but small. See `training-python/ARCHITECTURE.md` for the full table, including the GRU and the split by how busy the instrument is.
