# int8 quantization

## In plain words

Write the notes with small whole numbers instead of long decimals. Smaller notes, more of them fit in fast memory, at a small cost in accuracy.

Connects to: Stacks on kv.

Status: done. Code: `CacheFormat::Int8PerHead` and `Int8PerToken` in `concepts/01-model/transformer` (`engine_avx2.cpp`).

## Purpose

Shrink the per-instrument cache so more instruments fit in fast memory. Keys and values are stored as 8-bit integers plus a float scale, and the question is how much accuracy that costs.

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

`engine.make_cache(cache, CacheFormat::Int8PerHead)` or `Int8PerToken`; `engine.step` is unchanged. Two granularities are compared: one scale per (trade, head) shares 8 values; one scale per trade shares all 32 values. Keys and values have separate scales.

## Data layout and memory

Scale = largest absolute value / 127; each value is divided by the scale and rounded to the nearest integer, ties to even (`vcvtps2dq`). All-zero vectors get scale 0. Keys are stored transposed, values row by row, as in the fp32 cache. At attention time keys are converted back to float on the fly, the 8 scores of a chunk are multiplied by their 8 scales, and for values the attention weight is multiplied by the scale before the weighted sum. The newest trade is also read back from its quantised copy, so there is one consistent version of every trade.

Memory per instrument (confirmed by `cache.bytes()` and a test): fp32 65,536 bytes; int8 per head 24,576 bytes (2.67 times smaller; each 8 values carry a 4-byte scale); int8 per trade 18,432 bytes (3.56 times smaller). Storing the scales as 16-bit floats would improve the first to about 3.2 times; that is not done.

## Threading model

Not applicable yet.

## How it is tested (oracle, differential checks, mutation checks)

Oracle: the double-precision reference with the same quantise and dequantise applied to every key and value (`forward_fake_quant`). The int8 cache must agree with it to float rounding: the median relative difference is below 2e-5 on every model shape (measured medians are about 1e-6), over 500-trade streams that wrap the ring. A few outputs can differ more, because the reference computes the numbers in double and the engine in float, so a value sitting exactly on a rounding boundary can land one level apart; the test therefore checks the median and the 90th percentile (loosely) instead of only the maximum.

Quantiser tests: hand cases (zeros, signs, ties to even, a negative maximum, 8 and 32 values) and 500 random vectors where every reconstructed value is within half a step. The int8 cache is also checked to be close to but not equal to the fp32 cache, its memory is checked against the arithmetic, and 1,000 steps make zero allocations.

Mutation check: 23 deliberate bugs in the quantiser, scale handling, indexing and sizes; 22 are caught. The survivor removes the clamp to plus or minus 127, which can never trigger because the scale is chosen from the maximum (a value can exceed 127 by one float rounding step but still rounds to 127), so it is equivalent. Clean under AddressSanitizer, UndefinedBehaviorSanitizer and Clang 18.

## Expected result and what would count as a surprise

Expected: 2.7 to 3.6 times less memory for a very small accuracy change. A surprise would be a visible loss of R-squared, or int8 being faster for a single instrument (it adds conversion work, and one instrument's cache already fits in the CPU's L1 cache, so there is nothing to win yet).

## Measured result

Trained transformer, test day 2023-06-07, the same 4,000 chunks as the main evaluation, streamed through the C++ engine one trade at a time, scored at positions 127 and later:

| cache | bytes per instrument | R-squared volatility | R-squared trade gap | mean / 99th percentile / max change of the output vs the fp32 cache |
|---|---|---|---|---|
| fp32 | 65,536 | 0.72455 | 0.78471 | (max difference from PyTorch: 1e-6) |
| int8, scale per head | 24,576 (2.67x smaller) | 0.72456 | 0.78471 | 5.3e-4 / 2.0e-3 / 7.0e-3 |
| int8, scale per trade | 18,432 (3.56x smaller) | 0.72456 | 0.78472 | 7.3e-4 / 2.6e-3 / 1.7e-2 |

(The outputs are in standardised units, where the spread of the predictions is about 1.) The R-squared is unchanged to the fifth decimal; the differences of about 1e-5 are noise in either direction, not an improvement. So on this model and this day, int8 keys and values cost no measurable accuracy and save up to 3.6 times the memory. The per-trade scale is smaller and slightly noisier at the extremes; the per-head scale is the safer choice and costs 33% more memory.

Speed for one instrument gets slightly worse, as expected: cached step, window full, p50 over three runs: fp32 2.9 to 3.2 us, int8 per head 3.2 to 3.5 us, int8 per trade 3.2 to 3.5 us (p99 5.4 to 9.6 us against 3.7 to 5.8 us). The memory saving only turns into speed when many instruments compete for the CPU cache; that is what Phase 7 measures. Caveat: this is one trained model, one day, and two quantisation granularities, and the keys of this model may be unusually easy to quantise.
