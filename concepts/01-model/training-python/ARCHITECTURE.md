# Training (Python)

## In plain words

Where the model learns, using earlier days of data and testing on later days so the results are honest.

Connects to: Produces the weights file the C++ engine loads.

Status: done: tokens, training, evaluation and export all run (`train.py`, `evaluate.py`, `export_weights.py`).

## Purpose

Learn from earlier days, test on a later day, and write the weights the C++ engine loads.

## Diagram

```mermaid
flowchart LR
  RAW["Converted trade files<br/>from the data pipeline"] --> SEQ["Build token sequences<br/>with the 128-trade window"]
  SEQ --> SPL{"Split by day"}
  SPL -->|"earlier days"| TR["Train transformer and GRU"]
  SPL -->|"later days"| EV["Evaluate against the<br/>trivial baseline"]
  TR --> EV
  EV --> REP["Honest report<br/>even if only slightly above chance"]
  TR --> EXP["Export weights and bucket edges<br/>in the weight format"]
```

## Interfaces

- `python train.py transformer|gru --steps 3000` reads the converted event files and writes `{kind}.pt`, `meta.json` (bucket edges, target mean and std) and a log.
- `python evaluate.py` scores both models and two baselines on the test day.
- `python export_weights.py transformer|gru` writes the weight file; `roundtrip_check.py` compares it with the C++ tool.
- `python parity_fixture.py random|trained DIR` records PyTorch outputs that the C++ engine is checked against (see transformer).

## Data layout and memory

Split by day, never by random rows: train 2023-06-01 to 06-05, validation 06-06 (picks the best checkpoint), test 06-07 (touched only by `evaluate.py`). Bucket edges are fitted on training days only.

Tokens: price move (zero, plus or minus 8 magnitude buckets), size (16 quantile buckets), time gap since the previous trade (same millisecond, then 11 buckets), side. Targets: next-20-trade volatility and gap, both on a log1p scale. The persistence baseline is a least-squares line fitted on training data from the same quantities measured over the previous 20 trades. Training: 3,000 steps, batch 64, sequences of 256 trades, AdamW with a schedule, loss on positions 16 and later, CPU only.

## Threading model

Not applicable (PyTorch uses 6 CPU threads).

## How it is tested (oracle, differential checks, mutation checks)

36 Python tests, including: tokens against a slow loop oracle, targets against a loop oracle, a no-future-leak test, alignment of token and target, the exact quantile values of the bucket edges, reader error cases (each header field checked on its own, short reads), the day split (train before validation before test, no overlap), the sampler reaching the last valid start, R-squared and correlation on known values, checks against real data (first USDCUSDT record equals the CSV row), and the model tests.

Mutation check on the Python data code: 37 deliberate bugs in tokenizer, targets, sampler, day split, reader and metrics; 36 are caught. The survivor makes the baseline start one token early; the result is still NaN there, because the index wraps to a negative number and `log1p` of a value below -1 is NaN, so it is equivalent. The first round of this check exposed untested code (bucket quantiles, header fields checked one at a time, short reads, the day split), and tests were added for each before the numbers above.

## Expected result and what would count as a surprise

Expected: a modest improvement over persistence. Surprise: a big one (leakage) or none (the model is not worth caching).

## Measured result

Test day, 4,000 chunks x 129 scored positions. R-squared:

| group | model | volatility | trade gap |
|---|---|---|---|
| all 184 instruments | persistence baseline | 0.681 | 0.728 |
| | transformer | 0.725 | 0.785 |
| | GRU | 0.728 | 0.792 |
| quiet third (under 27,559 trades that day) | persistence | 0.545 | 0.393 |
| | transformer | 0.601 | 0.523 |
| | GRU | 0.603 | 0.534 |
| busy third (over 75,240 trades that day) | persistence | 0.720 | 0.667 |
| | transformer | 0.778 | 0.746 |
| | GRU | 0.788 | 0.757 |

How to read it: both models beat the baseline with a confidence interval that excludes zero (about +0.04 to +0.06). The R-squared is pooled over all instruments, so part of it is just "busy instruments have different levels from quiet ones", which the baseline also gets; that is why the baseline is already high. The gain is largest on the gap target of quiet instruments (+0.13 to +0.14). One test day and one week of one exchange's futures data: the numbers say nothing about other periods or markets.

Training time on a Ryzen 5 5600H: transformer 578 s, GRU about 12 minutes for 3,000 steps (the GRU run overlapped other jobs, so its time is not a clean speed comparison).
