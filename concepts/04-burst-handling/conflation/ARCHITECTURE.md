# Conflation

## In plain words

When a rush of trades arrives and a worker falls behind, skip the older trades of an instrument if a newer one is already waiting, because stale news is worthless. The cost is that the skipped trades are never seen by the model, so I measured what that costs in prediction quality.

Connects to: Sits inside the sharded server (sharding-pinning), between the queue and the model. Results are in the staleness document.

Status: done. Code: `include/nc/conflate.hpp` and the `Conflation::Latest` mode of `ShardServer`, quality study in `src/conflation_study.py` (10 tests), raw numbers in `conflation_results.json`.

## Purpose

Keep latency low during bursts by processing only the newest waiting trade of each instrument, and report honestly how much that costs in prediction accuracy.

## Diagram

```mermaid
flowchart LR
  Q["Waiting in the queue:<br/>A1, B1, A2, A3"] --> G["Worker takes everything waiting<br/>(up to 1024 trades)"]
  G --> KL["Keep only the newest<br/>trade of each instrument"]
  KL --> PR["Process B1 and A3"]
  G --> SK["Skipped: A1, A2<br/>counted and reported"]
```

Old news is worthless, so skipping it lowers the delay for the news that matters. When the worker keeps up there is only one trade waiting each time and nothing is skipped.

## Interfaces

`ServerConfig::conflation` (`Off` or `Latest`), `conflate_batch` (most trades taken off the queue at once, default 1,024) and `record_capacity` (log what was processed). `WorkerStats::dropped` counts skipped trades; `WorkerStats::log` has the trade number and finish time of every processed trade. `nc::Conflator::select(events, n, keep)` is the pure rule: it marks the newest trade of each instrument in a batch.

## Data layout and memory

The worker keeps a batch buffer of `conflate_batch` trades (24 bytes each), a keep flag per trade, and one 4-byte index per instrument. No allocation after start.

## Threading model

The router is unchanged. Each worker, instead of taking one trade at a time, takes everything waiting (at most the batch size), keeps the newest per instrument, and processes those in arrival order. The conflation decision is local to the worker, so it needs no coordination. Order inside an instrument is kept, and the newest trade of an instrument is never dropped.

## How it is tested (oracle, differential checks, mutation checks)

C++ (10 new cases in `shard_tests.cpp`, 27 in all): the pure rule keeps exactly the newest trade of each instrument, batches do not leak into each other, a single trade is always kept, and nothing is dropped when no instrument repeats. The server: three burst runs (1 and 3 workers, fp32 and int8, large and tiny batches) check that processed plus dropped equals what was sent, nothing is processed twice, per-worker order is preserved, the newest trade of every instrument is processed, and the last outputs equal, bit for bit, an ordinary engine fed exactly the trades that were processed (read from the log). A flood of 30,000 trades of one instrument must be more than half conflated; with conflation off nothing is dropped; an idle server that keeps up (trades one millisecond apart) drops nothing; logged finish times are real and never go backwards.

ThreadSanitizer, ASan, UBSan and Clang 18: clean. Python (`tests/test_conflation_study.py`, 10 cases): the kept trades are the last of each group, a partial last group is not kept, g = 1 equals the plain model, changing a dropped trade changes no answer while changing a kept trade does, the targets returned belong to the kept trades, and the bootstrap interval is zero for identical predictions and negative for a worse one.

Mutation check (C++): 24 deliberate bugs in the rule, the worker loop, the logging and the queues. The first run caught 19. Two survivors were the same redundancy (a stamp-and-epoch mechanism in the rule that never changed any result), so I deleted that code instead of testing it. The other three showed missing tests: finish times could be recorded as 0, a policy that dropped only one trade per batch passed all the invariants (now the flood test catches it), and a sleeping consumer not being woken by close (queue-compare document). All are now caught. I did not run a mutation check on `conflation_study.py`.

## Expected result and what would count as a surprise

Expected: far shorter tails and far fewer out-of-date answers during bursts, paid for with a loss of prediction quality that grows with the share of trades skipped. A surprise would be no quality cost (the model not needing every trade) or a large cost at light dropping.

## Measured result

Quality cost, test day 2023-06-07, 800 chunks of 1,152 trades, the model that scores 0.7348 / 0.7890 (volatility / gap) on the same chunks without conflation. For g = 2, 3, 4, 8 the worker keeps the last trade of each group of g and the model sees only those. Scores are on the same trades as the full-history answers and the cost is a paired bootstrap 95% interval of conflated minus full history:

| Group size | Trades dropped | Conflated vol / gap | Full history, same trades | Cost, volatility | Cost, gap |
|---|---|---|---|---|---|
| 1 | 0% | 0.7348 / 0.7890 | same | 0 | 0 |
| 2 | 50% | 0.7254 / 0.7647 | 0.7328 / 0.7866 | -0.0100 to -0.0055 | -0.0256 to -0.0187 |
| 3 | 66.7% | 0.7202 / 0.7451 | 0.7308 / 0.7844 | -0.0145 to -0.0075 | -0.0454 to -0.0337 |
| 4 | 75% | 0.7104 / 0.7284 | 0.7282 / 0.7839 | -0.0245 to -0.0120 | -0.0649 to -0.0475 |
| 8 | 87.5% | 0.6933 / 0.6936 | 0.7171 / 0.7863 | -0.0350 to -0.0136 | -0.1207 to -0.0695 |

Dropping half the trades costs about 0.008 R-squared on volatility and about 0.02 on the gap; dropping three quarters costs about 0.02 and 0.06. The gap target suffers more than volatility. A guess, not tested: the time-gap token of a kept trade still measures the gap since the trade just before it in the original stream, not since the previous kept trade, so the model sees an inconsistent clock; merging the gaps when conflating might recover part of the cost. The g = 8 row scores only 17 positions per chunk, so its intervals are wide.

What the replay dropped (staleness document): 33% to 44% of the trades, which sits between the g = 1 and g = 2 rows, so the quality cost is between zero and the g = 2 row. I did not measure the exact cost for the replay's own drop pattern.

Limits: one model, one test day; the study drops every g-th trade in a regular pattern while a real burst drops irregular groups; tokens fed as they are (no merged gap).
