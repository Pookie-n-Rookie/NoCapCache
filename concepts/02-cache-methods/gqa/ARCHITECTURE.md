# Shared keys and values (GQA)

## In plain words

Normally every attention head keeps its own notes (keys and values) about each past trade. Here several heads share one set of notes, so the cache shrinks. The model has to be retrained for this. Result: with 2 sets of notes instead of 4 the cache is half the size, with 1 set it is a quarter, and prediction quality stayed within about 0.002 R-squared of the ordinary model. Stacked with int8, one instrument's history fits in 6,144 bytes instead of 65,536 (10.7 times smaller).

Connects to: Stacks on the kv cache and the int8 cache.

Status: done. Code: `kv_heads` in `concepts/01-model/training-python/nc_model/model.py` (flag `--kv-heads` in `train.py`), `kv_heads()` in the weight reader, the engine in `concepts/01-model/transformer`, and the study in `concepts/02-cache-methods/gqa` (`src/gqa_study.py`, `tests/test_gqa_model.py`, results in `gqa_results.json`).

## Purpose

Answer: how much cache can be removed by letting query heads share keys and values, what does it cost in prediction quality, and does it stack with int8? Three models trained with the same recipe (4,000 steps, same data, one run each): 4 key/value heads (the ordinary model), 2, and 1.

## Diagram

```mermaid
flowchart LR
  subgraph FULL["Ordinary: each head keeps its own notes"]
    Q1["Head 1"] --> K1["Keys and values 1"]
    Q2["Head 2"] --> K2["Keys and values 2"]
    Q3["Head 3"] --> K3["Keys and values 3"]
    Q4["Head 4"] --> K4["Keys and values 4"]
  end
  subgraph TWO["2 sets: pairs of heads share"]
    A1["Head 1"] --> S1["Keys and values A"]
    A2["Head 2"] --> S1
    A3["Head 3"] --> S2["Keys and values B"]
    A4["Head 4"] --> S2
  end
  subgraph ONE["1 set: all heads share"]
    P1["Head 1"] --> KS["Keys and values, shared"]
    P2["Head 2"] --> KS
    P3["Head 3"] --> KS
    P4["Head 4"] --> KS
  end
```

Queries and the distance penalty (ALiBi slopes) stay per head; only the stored keys and values are shared. Head h reads set `h / (heads / kv_heads)`.

## Interfaces

- Training: `train.py transformer --kv-heads 2`. `kv_heads` equal to the head count (the default) gives exactly the original model and weights.
- Weight file: no format change. The number of key/value heads is read from the shape of `blocks.N.qkv.weight`, which has `d + 2 * kv_heads * head_size` rows (96 for the ordinary model, 64 for 2, 48 for 1). `nc::kv_heads(weights)` returns it (0 if the shape fits no valid count), and `check_shapes` and `Engine::init` refuse anything else. Old files still load.
- Engine: nothing new for callers. Flat, paged, budget and both int8 caches all work, with the stored width `kvd = kv_heads * head_size` in place of `d`.

## Data layout and memory

Keys and values per trade are `kvd` wide instead of 32, so every cache format shrinks by `kvd / 32`. Measured by `nc_eval_stream`, bytes per instrument (window 128):

| Key/value heads | Parameters | fp32 | int8 per head | int8 per token |
|---|---|---|---|---|
| 4 (ordinary) | 18,722 | 65,536 | 24,576 | 18,432 |
| 2 | 16,610 | 32,768 | 12,288 | 10,240 |
| 1 | 15,554 | 16,384 | 6,144 | 6,144 |

With one key/value head the two int8 formats are the same thing (one group). Paged pages shrink by the same factor (tested). Per-step time in the same runs (1,024,000 steps each, one run, not a repeated benchmark): 2.80, 2.52 and 2.49 us for fp32, so a smaller cache is not slower.

## Threading model

None added. The caches are still owned by one worker each.

## How it is tested (oracle, differential checks, mutation checks)

- Oracle: a grouped model must equal an ordinary model whose key and value weights are copied to every head of each group. Checked in Python (PyTorch, 8 tests in `tests/test_gqa_model.py`) and in C++ (reference and AVX2, whole sequences and all three cache formats, bit for bit). A companion test swaps two groups and requires the answers to differ, so the oracle cannot pass with a wrong mapping.
- Independent: `nc_parity` against PyTorch on three new random grouped models (2 heads, 1 head with a small window, 8 query heads over 2 groups); all pass with the existing six.
- C++ engine tests went from 41 to 52 cases: kv heads read from the shape, grouped AVX2 against the reference, cache equals full recompute bit for bit, int8 against the fake-quantised reference, paged equals flat, budget equals a smaller window, memory and page-size arithmetic, and refusal of widths that fit no head count.
- Mutation check: 23 mutants of the grouping code (head mapping interleaved instead of blocked, wrong scale group, wrong value offset or stride, wrong page and block sizes, wrong cache sizes, wrong shape check) were all killed. A 24th mutant did not apply (its search pattern did not match), so it was not tested; two others cover the same line.
- Sanitizers: engine, weight and shard tests pass under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer; the engine tests also pass under Clang 18; `ctest` passed 10 of 10 groups on three repeats.
- While doing this, the shard test `an_idle_conflating_server_processes_every_trade` failed once under load because it waited a fixed 1 ms per trade. It now waits until the worker reports the trade handled (new `ShardServer::handled()`), and passed six repeats.

## Expected result and what would count as a surprise

Expected: a small quality loss that grows as sharing increases. A surprise would be no loss at all, or a gain.

## Measured result

Test day, 4,000 chunks of 256 trades, scored at positions 127 and later, R-squared of volatility and gap. The last two columns are the 95% interval of the difference from the ordinary model in fp32 (resampling chunks, same chunks for every row):

| Key/value heads | Cache | R2 vol | R2 gap | vol vs ordinary | gap vs ordinary |
|---|---|---|---|---|---|
| 4 | fp32 | 0.7246 | 0.7847 | 0 | 0 |
| 2 | fp32 | 0.7223 | 0.7864 | -0.0040 to -0.0004 | +0.0009 to +0.0025 |
| 2 | int8 per head | 0.7223 | 0.7864 | -0.0040 to -0.0003 | +0.0009 to +0.0025 |
| 2 | int8 per token | 0.7223 | 0.7864 | -0.0041 to -0.0004 | +0.0009 to +0.0025 |
| 1 | fp32 | 0.7232 | 0.7854 | -0.0031 to +0.0002 | +0.0001 to +0.0014 |
| 1 | int8 per head or token | 0.7232 | 0.7854 | -0.0029 to +0.0002 | -0.0001 to +0.0014 |

What this says and does not say:
- Sharing cost at most about 0.002 R-squared on volatility, and the gap score went up slightly for both grouped models. The 2-set model's intervals exclude zero in both directions (a small loss on volatility, a small gain on gap); the 1-set model's volatility interval includes zero.
- Each variant was trained once. The difference between two training runs of the same model was not measured, so changes of this size (a few thousandths) may be training luck as much as an effect of sharing. The sensible reading is "no visible loss at this model size", not "sharing helps the gap".
- Int8 on top of sharing changed nothing visible at four decimals, in line with the earlier int8 result.
- This is a tiny model (head size 8) on one test day; larger models and other days were not tried.

Net: at the same quality, one key/value head with an int8 cache needs 6,144 bytes per instrument against 65,536 for the ordinary fp32 model.
