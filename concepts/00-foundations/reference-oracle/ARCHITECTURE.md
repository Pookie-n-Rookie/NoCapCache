# Reference oracle: architecture

Written before the code. Updated afterwards with measured numbers only.

## Purpose
For every fast piece, a deliberately simple and slow version that is easy to read and obviously correct. Fast code is checked against it, so a speedup can never hide a wrong answer.

## What gets an oracle
- Transformer step: plain double-precision code that recomputes attention over the whole window, with no cache and no tricks.
- KV cache: the oracle is the full recompute above; outputs must match.
- int8 quantization: compare against the float result; the difference is the measured cost.
- Page pool: a simple vector per instrument.
- Eviction: a plain deque with a straightforward scoring rule.
- Histogram: sort all samples and take exact percentiles.
- Queue: a mutex-protected queue.
- Data merge: load everything and sort.

## Rules
- No SIMD, no threads, no cleverness in an oracle. If it is hard to read, it is wrong.
- Oracles live next to the concept they check and are used only by tests and benchmarks.
- An oracle is never "fixed" to match the fast code. If they disagree, find out why first.

## Comparison policy
- Exact equality for integers, indices, counts and ordering.
- For floating point: a stated relative and absolute tolerance per component, written down with the reason.
- For quantized paths: tolerance is the thing being measured, so the report shows the error distribution, not just pass or fail.

## Differential testing
Run oracle and fast version on the same inputs, including random inputs with fixed seeds and real recorded streams, and compare every output.

## Mutation checks
After each new test suite, break the code on purpose in several ways and confirm at least one test fails each time. Surviving mutants are reported and either killed with a new test or explained.

## Measured result
(empty until built)
