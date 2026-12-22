# Reference oracle

## In plain words

A deliberately simple, slow version of every fast component. It is easy to read and almost impossible to get wrong.

Fast code is easy to get subtly wrong. By running both versions on the same input and comparing, any speedup is proven to keep the right answer.

Connects to: The tests of every other concept use it.

Status: not built.

Written before the code. Updated afterwards with measured numbers only.

## Purpose
For every fast piece, a deliberately simple and slow version that is easy to read and obviously correct. Fast code is checked against it, so a speedup can never hide a wrong answer.

## Diagrams

```mermaid
flowchart LR
  IN["Same input<br/>fixed-seed random and real recorded"] --> F["Fast version"]
  IN --> O["Oracle<br/>simple and slow"]
  F --> CMP{"Compare with the<br/>stated tolerance"}
  O --> CMP
  CMP -->|"match"| PASS["Pass"]
  CMP -->|"differ"| INV["Investigate first.<br/>Never edit the oracle to fit."]
  PASS --> MUT["Mutation check:<br/>break the code on purpose,<br/>a test must fail"]
```

Which oracle checks which piece:

```mermaid
flowchart LR
  subgraph FASTSIDE["Fast components"]
    A1["Transformer step with cache"]
    A2["int8 cache"]
    A3["Page pool"]
    A4["Eviction"]
    A5["Histogram"]
    A6["SPSC queue"]
    A7["Data merge"]
  end
  subgraph ORACLES["Oracles"]
    B1["Double precision full recompute"]
    B2["Float result"]
    B3["Vector per instrument"]
    B4["Plain deque with simple scoring"]
    B5["Sort all samples"]
    B6["Mutex queue"]
    B7["Load all, then sort"]
  end
  A1 --- B1
  A2 --- B2
  A3 --- B3
  A4 --- B4
  A5 --- B5
  A6 --- B6
  A7 --- B7
```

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
Tests: 4 oracle self-tests on hand-computed answers pass. Overall mutation result across the whole of Phase 0: 32 mutants, 30 killed, 2 survived (both equivalent, see data-pipeline). Earlier rounds found real weak spots: no test noticed a percentile reported above the true maximum, a histogram reset keeping the old minimum, or the clock overhead statistic returning the maximum instead of the median. Each got a test.

The oracles used so far: exact percentile by sorting, decimal parsing by string manipulation, and the merge by sorting the union. They are compared against the fast versions on fixed-seed random inputs and on real data.
